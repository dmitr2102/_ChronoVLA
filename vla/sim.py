"""Сторона симулятора: задача TimedTransfer из MIKASA-Robo с задержкой в секундах,
заданной на эпизод; скриптовый решатель; запись демонстраций; сервер для замкнутого контура.

Запуск (окружение chronovla-sim):
  PYTHONNOUSERSITE=1 env -u PYTHONPATH ~/miniconda3/envs/chronovla-sim/bin/python -W ignore sim.py calib --n 40
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

# В этом окружении torch без CUDA, а ManiSkill 3.0.0b15 вызывает синхронизацию безусловно.
torch.cuda.synchronize = lambda *a, **k: None
torch.set_num_threads(2)  # среда на одном эпизоде; больше потоков только мешают параллельным процессам

import gymnasium as gym  # noqa: E402
import sapien  # noqa: E402
from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver  # noqa: E402
from mani_skill.utils.registration import register_env  # noqa: E402
from mikasa_robo_suite.vla.memory_envs.timed_transfer_vla import TimedTransferVLABaseEnv  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DT, make_spec as _make_spec_old  # noqa: E402
from tasks import MSUITES, end_step, make_spec_m  # noqa: E402
from cmds import ACC, BEG, END  # noqa: E402


def make_spec(suite, i):
    return make_spec_m(suite, i) if suite in MSUITES else _make_spec_old(suite, i)


OPEN, CLOSED = 1.0, -1.0
Z_LIFT = 0.20
STRIDE = 2          # как у авторов: каждая вторая точка пути
TAIL_STEPS = 20     # неподвижные шаги после завершения
SETTLE_STEPS = 10   # пауза над диском перед планированием опускания
LAG_SLOW, LAG_FAST = 2.2, 2.5   # отставание руки от плана в шагах (подобрано по калибровке)
POST_STEPS = 60     # через столько шагов после цели задание считается законченным (в демонстрациях — 41–45)
TRACE_AFTER = 40    # диагностика (spec["trace"]): путь схвата пишется до события-якоря и ещё столько шагов
# Роли намерения (наборы r*): что происходит в момент t*. «start» — робот трогается: момент старта считается
# по первому сдвигу схвата на 2 см минус START_LAG шагов (столько от первой команды движения до сдвига
# на 2 см у скриптового решателя). «pick» — куб схвачен: решатель начинает опускание к кубу за
# (длина пути + GRASP_LAG) шагов до t* (GRASP_LAG — от последней точки пути до признака «схвачен»).
START_LAG = int(os.environ.get("CHRONO_START_LAG", 5))
GRASP_LAG = int(os.environ.get("CHRONO_GRASP_LAG", 2))
Z_ON_DISC = 0.066   # порог высоты центра куба в условии «куб на красном диске» (DISC_HALF_HEIGHT*2 + CUBE_HALF_SIZE*3)
SLOW_LIMIT = float(os.environ.get("CHRONO_SLOW", 0.3))   # предел скорости суставов при «бережном» опускании
# Шаг 1б (эпизоды со списком намерений, spec["multi"]). Касание («нажми на куб») — сила между пальцами закрытого
# схвата и кубом. Решатель опускает схват к верхней грани куба (цель — на TAP_DZ ниже высоты касания TAP_C над
# гранью) и начинает опускание за (шаг пересечения высоты касания по плану + TAP_LAG) шагов до t*.
PLACE_LEAD = 9
TAP_C = float(os.environ.get("CHRONO_TAP_C", 0.0))
TAP_DZ = float(os.environ.get("CHRONO_TAP_DZ", 0.004))
TAP_LAG = float(os.environ.get("CHRONO_TAP_LAG", 2.0))
TOUCH_N = 0.5       # порог силы касания, Н
CMD_THR, CMD_LAG = 0.03, int(os.environ.get("CHRONO_CMD_LAG", 2))
FS_SLACK = {ACC: 20, BEG: 10}   # фальстарт: сдвиг схвата больше 5 см раньше начала подготовки минус столько шагов
# Этап 2, шаг 2а (удержание и повтор). «Нажми и держи»: схват давит на куб глубже (цель на HOLD_DZ ниже высоты касания),
# чтобы сила не пропадала от малых отклонений позы; состояние «нажато» кончается, когда сила исчезла. Решатель начинает
# подъём за REL_LEAD шагов до конца удержания. «Подними и держи»: состояние «куб поднят» — куб выше исходного на RAISED;
# решатель начинает опускать за (шаг пересечения этой высоты по плану + LOWER_LAG) шагов до конца.
# Звено повтора: спуск из позы над кубом после предыдущего нажатия, отставание руки чуть больше (CHAIN_LAG).
# «Подними куб к моменту» (с этапа 2 — куб поднят в момент, а не схват закрыт): схват закрывается за LIFT_PRE шагов до
# момента, подъём начинается за (шаг пересечения высоты RAISED по плану + LIFT_LAG) шагов.
HOLD_DZ = float(os.environ.get("CHRONO_HOLD_DZ", 0.012))
REL_LEAD = int(os.environ.get("CHRONO_REL_LEAD", 1))
LOWER_LAG = float(os.environ.get("CHRONO_LOWER_LAG", 2.5))
CHAIN_LAG = float(os.environ.get("CHRONO_CHAIN_LAG", 2.3))
LIFT_PRE = int(os.environ.get("CHRONO_LIFT_PRE", 16))
LIFT_LAG = float(os.environ.get("CHRONO_LIFT_LAG", 2.5))
RAISED = 0.05
DEBOUNCE = 5        # шагов: разрыв касания короче этого — дребезг, а не новое нажатие


@register_env("ChronoTransfer-v0", max_episode_steps=10**9)
class ChronoTransferEnv(TimedTransferVLABaseEnv):
    """TimedTransfer, где момент сигнала и задержка задаются в options при reset."""

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        sig = int(options.get("signal_step", 2))
        delay = int(options.get("delay_steps", self.DELAY_STEPS))
        self.signal_step[env_idx] = sig
        self.window_start[env_idx] = sig + int(delay * (1 - self.TOLERANCE_FRAC))
        self.window_end[env_idx] = sig + int(delay * (1 + self.TOLERANCE_FRAC))


@register_env("ChronoTwoLamps-v0", max_episode_steps=10**9)
class ChronoTwoLampsEnv(ChronoTransferEnv):
    """Две лампы рядом за дисками: одна загорается зелёным (это лампа MIKASA), другая жёлтым.
    Моменты загорания и сторона задаются в options; окно успеха MIKASA считается от якоря инструкции."""

    LAMP_GAP = 0.07

    def _load_scene(self, options):
        super()._load_scene(options)
        from mikasa_robo_suite.vla.utils import shapes
        yellow = np.array([255, 200, 0, 255], dtype=np.float32) / 255.0
        parts = shapes.build_color_switch_lamp(
            scene=self.scene, name="second_lamp", body_type="kinematic", add_collision=False,
            initial_pose=sapien.Pose(p=[0.0, 0.0, self.HEIGHT_OFFSET]),
            base_radius=self.LAMP_BASE_RADIUS, base_half_height=self.LAMP_BASE_HALF_HEIGHT,
            stem_radius=self.LAMP_STEM_RADIUS, stem_half_height=self.LAMP_STEM_HALF_HEIGHT,
            bulb_radius=self.LAMP_BULB_RADIUS,
            bulb_off_color=np.array([220, 220, 220, 255], dtype=np.float32) / 255.0, bulb_on_color=yellow)
        self.lamp2_body, self.lamp2_off, self.lamp2_on = parts["body"], parts["bulb_off"], parts["bulb_on"]
        shapes._set_actor_visual_rgba(self.lamp2_on, yellow, emission_scale=3.0, remove_textures=True)
        n = self.num_envs
        self.lamp2_step = torch.zeros(n, dtype=torch.int64)
        self.lamp2_on_pos = torch.zeros((n, 3))
        self.lamp2_off_pos = torch.zeros((n, 3))

    def _initialize_episode(self, env_idx, options):
        # gym.make делает первый сброс без options: тогда лампы загораются по умолчанию
        options = dict(dict(lamp_g=2, lamp_y=4, green_left=True, anchor_step=2), **(options or {}))
        super()._initialize_episode(env_idx, dict(options, signal_step=options["lamp_g"],
                                                  delay_steps=options.get("delay_steps", self.DELAY_STEPS)))
        from mani_skill.utils.structs.pose import Pose
        q = torch.tensor([[1.0, 0, 0, 0]]).repeat(len(env_idx), 1)
        base = self.lamp_on_pos[env_idx].clone()
        side = -1.0 if options["green_left"] else 1.0      # y < 0 — слева на виде сверху
        p1, p2 = base.clone(), base.clone()
        p1[:, 1] += side * self.LAMP_GAP
        p2[:, 1] -= side * self.LAMP_GAP
        hid = torch.tensor([0, 0, self.HEIGHT_OFFSET])
        self.lamp_body.set_pose(Pose.create_from_pq(p=p1, q=q))
        self.lamp_bulb_off.set_pose(Pose.create_from_pq(p=p1, q=q))
        self.lamp_bulb_on.set_pose(Pose.create_from_pq(p=p1 + hid, q=q))
        self.lamp_on_pos[env_idx], self.lamp_off_pos[env_idx] = p1, p1 + hid
        self.lamp2_body.set_pose(Pose.create_from_pq(p=p2, q=q))
        self.lamp2_off.set_pose(Pose.create_from_pq(p=p2, q=q))
        self.lamp2_on.set_pose(Pose.create_from_pq(p=p2 + hid, q=q))
        self.lamp2_on_pos[env_idx], self.lamp2_off_pos[env_idx] = p2, p2 + hid
        self.lamp2_step[env_idx] = int(options["lamp_y"])
        a = int(options["anchor_step"])
        d = int(options.get("delay_steps", self.DELAY_STEPS))
        self.window_start[env_idx] = a + int(d * (1 - self.TOLERANCE_FRAC))
        self.window_end[env_idx] = a + int(d * (1 + self.TOLERANCE_FRAC))

    def evaluate(self):
        info = super().evaluate()
        el = self.elapsed_steps.to(torch.int64).reshape(-1)
        on = el >= self.lamp2_step
        off_pose = self.lamp2_off.pose.raw_pose.clone()
        off_pose[:, :3] = torch.where(on[:, None], self.lamp2_off_pos, self.lamp2_on_pos)
        self.lamp2_off.pose = off_pose
        on_pose = self.lamp2_on.pose.raw_pose.clone()
        on_pose[:, :3] = torch.where(on[:, None], self.lamp2_on_pos, self.lamp2_off_pos)
        self.lamp2_on.pose = on_pose
        info["lamp2_on"] = on
        return info


class PlanFail(Exception):
    pass


class Sim:
    """Один симулятор. Сцена выбирается по описанию эпизода: с одной лампой или с двумя (spec["dual"])."""

    def __init__(self):
        self.envs = {}
        self.planner = None

    def _use(self, dual):
        if dual not in self.envs:
            env = gym.make("ChronoTwoLamps-v0" if dual else "ChronoTransfer-v0", num_envs=1, obs_mode="rgb",
                           control_mode="pd_joint_pos", render_mode="rgb_array")
            assert abs(env.unwrapped.control_timestep - DT) < 1e-9
            self.envs[dual] = [env, None, None]
        if getattr(self, "_dual", None) != dual:
            if getattr(self, "_dual", None) is not None:
                self.envs[self._dual][1:] = [self.planner, self.planner_slow]
            self._dual = dual
            self.env = self.envs[dual][0]
            self.u = self.env.unwrapped
            self.planner, self.planner_slow = self.envs[dual][1], self.envs[dual][2]

    # --- эпизод ---
    def reset(self, spec):
        self.spec = spec
        self.mind = {}              # что думает модель (для подписей в ролике): присылает оценщик командой "note"
        dual = bool(spec.get("dual"))
        self._use(dual)
        opts = dict(signal_step=spec["signal_step"], delay_steps=spec["delay_steps"])
        if dual:
            opts.update(lamp_g=spec["lamp_g"], lamp_y=spec["lamp_y"], green_left=spec["green_left"],
                        anchor_step=spec["signal_step"])
        obs, _ = self.u.reset(seed=spec["seed"], options=opts)
        u = self.u
        self.target = spec["signal_step"] + spec["delay_steps"]   # шаг, на котором куб должен оказаться на красном диске
        self.placed_at = None       # первый шаг, когда куб на красном диске
        self.grasped_at = None
        self.moved_at = None        # первый шаг, когда схват ушёл от исходной точки больше чем на 2 см
        self.pre_disp = 0.0
        self.post_ref, self.post_disp = None, 0.0
        self.tcp0 = u.agent.tcp.pose.p[0].numpy().copy()
        # диагностика: на каждом шаге [шаг, уход схвата от исходной точки, расстояние до куба], мм
        self.trace = [] if spec.get("trace") else None
        self.cube0 = u.blue_cube.pose.p[0].numpy().copy()
        self.info = u.get_info()
        self.multi = bool(spec.get("multi"))
        # журнал по шагам для эпизодов со списком намерений: положение схвата и признаки датчиков
        self.log = dict(k=[], tcp=[], grasp=[], on_red=[], touch=[], cube_z=[], act=[])
        self.last_act = None        # последняя команда (для журнала)
        self.act0 = np.concatenate([u.agent.robot.get_qpos()[0, :7].numpy(), [OPEN]]).astype(np.float32)   # команда покоя в начале
        self.grasp_at = self.touch_at = self.lifted_at = None
        self.cube_z0 = float(self.cube0[2])
        self.touches, self.releases, self.lowered_at, self._touch_prev = [], [], None, False   # этап 2: все касания и их концы
        self.rec = [] if spec.get("record") and not self.multi else None
        if self.rec is not None:
            self.rec.append(self.frame(self.pack(obs)))
        if self.planner is None:
            self.planner = PandaArmMotionPlanningSolver(
                self.env, debug=False, vis=False, base_pose=u.agent.robot.pose,
                visualize_target_grasp_pose=False, print_env_info=False,
                joint_vel_limits=2.0, joint_acc_limits=2.0)
            self.planner_slow = PandaArmMotionPlanningSolver(
                self.env, debug=False, vis=False, base_pose=u.agent.robot.pose,
                visualize_target_grasp_pose=False, print_env_info=False,
                joint_vel_limits=SLOW_LIMIT, joint_acc_limits=SLOW_LIMIT)
        return self.pack(obs)

    @property
    def k(self):
        return int(self.u.elapsed_steps[0])

    @property
    def signal_on(self):
        """Наступил ли якорь инструкции. В сцене с одной лампой — лампа; с двумя — названная лампа
        или сразу («сейчас»). Знание симулятора: модели оно не подаётся, если наблюдатель свой."""
        if not self.spec.get("dual"):
            return bool(self.info["signal_on"][0])
        return self.k >= self.spec["signal_step"]

    @property
    def lamps(self):
        """Состояние ламп (зелёная, жёлтая) для разметки наблюдателя; в сцене с одной лампой — (лампа, False)."""
        return (bool(self.info["signal_on"][0]), bool(self.info["lamp2_on"][0]) if "lamp2_on" in self.info else False)

    def touching(self):
        """Закрытый схват давит на куб: оба пальца сведены, между пальцем и кубом есть сила. Стоит за датчик усилия."""
        u = self.u
        if float(u.agent.robot.get_qpos()[0, 7:].max()) > 0.008:
            return False
        f = max(float(u.scene.get_pairwise_contact_forces(link, u.blue_cube)[0].norm())
                for link in (u.agent.finger1_link, u.agent.finger2_link))
        return f > TOUCH_N

    def _track2(self, info):
        self.info = info
        k, u = self.k, self.u
        g, t = bool(info["is_grasped"][0]), self.touching()
        cz = float(u.blue_cube.pose.p[0, 2])
        L = self.log
        L["k"].append(k)
        L["tcp"].append(u.agent.tcp.pose.p[0].numpy().copy())
        L["grasp"].append(g)
        L["on_red"].append(bool(info["cube_on_red"][0]))
        L["touch"].append(t)
        L["cube_z"].append(cz)
        L["act"].append(self.last_act)
        if g and self.grasp_at is None:
            self.grasp_at = k
        if t and self.touch_at is None:
            self.touch_at = k
        if g and self.lifted_at is None and cz > self.cube_z0 + RAISED:
            self.lifted_at = k
        if t and not self._touch_prev:
            # дребезг: касание, вернувшееся не позже чем через DEBOUNCE шагов после разрыва, — то же нажатие
            if self.releases and len(self.releases) == len(self.touches) and k - self.releases[-1] <= DEBOUNCE:
                self.releases.pop()
            else:
                self.touches.append(k)
        if self._touch_prev and not t:
            self.releases.append(k)
        self._touch_prev = t
        if self.lifted_at is not None and self.lowered_at is None and cz <= self.cube_z0 + RAISED:
            self.lowered_at = k         # конец состояния «куб поднят»

    def _track(self, info):
        if self.multi:
            return self._track2(info)
        self.info = info
        k = self.k
        if self.placed_at is None and bool(info["cube_on_red"][0]):
            self.placed_at = k
        if self.grasped_at is None and bool(info["is_grasped"][0]):
            self.grasped_at = k
        disp = float(np.linalg.norm(self.u.agent.tcp.pose.p[0].numpy() - self.tcp0))
        if self.moved_at is None and disp > 0.02:
            self.moved_at = k
        if k <= self.spec["signal_step"]:
            self.pre_disp = max(self.pre_disp, disp)      # наибольший уход схвата до сигнала
        if self.trace is not None and k <= self.spec["signal_step"] + TRACE_AFTER:
            p = self.u.agent.tcp.pose.p[0].numpy()
            self.trace.append([k, int(round(disp * 1000)), int(round(float(np.linalg.norm(p - self.cube0)) * 1000))])
        done_at = self.target if self.spec.get("role", "place") == "place" else self.placed_at
        if done_at is not None and k >= done_at + POST_STEPS:   # движение после того, как задание закончено
            p = self.u.agent.tcp.pose.p[0].numpy()
            if self.post_ref is None:
                self.post_ref = p.copy()
            self.post_disp = max(self.post_disp, float(np.linalg.norm(p - self.post_ref)))

    def pack(self, obs):
        sd = obs["sensor_data"]
        return dict(base=sd["base_camera"]["rgb"][0].numpy(), hand=sd["hand_camera"]["rgb"][0].numpy(),
                    qpos=self.u.agent.robot.get_qpos()[0].numpy().astype(np.float32),
                    k=self.k, signal_on=self.signal_on, lamps=self.lamps,
                    # датчики робота (шаг 1б): шаг, на котором схват закрылся на кубе, и шаг своего касания
                    grasp_at=self.grasp_at, touch_at=self.touch_at,
                    # этап 2: «куб поднят» и все свои касания (стоят за датчики робота)
                    lifted_at=self.lifted_at, touches=list(self.touches))

    def step(self, action):
        self.last_act = np.asarray(action, dtype=np.float32).copy()
        obs, _, _, _, info = self.u.step(np.asarray(action, dtype=np.float32))
        self._track(info)
        o = self.pack(obs)
        if self.rec is not None:
            self.rec.append(self.frame(o))
        return o

    def frame(self, o, asleep=False):
        """Кадр ролика: вид сбоку, две камеры модели, подписи и шкала времени."""
        from PIL import Image, ImageDraw, ImageFont
        f = lambda size, bold=False: ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if bold else ""), size)
        s, k = self.spec, o["k"]
        if s.get("dual"):
            return self.frame2(o, asleep, f)
        W, TOP = 512 + 256, 118
        img = Image.new("RGB", (W, TOP + 512), (24, 24, 27))
        d = ImageDraw.Draw(img)
        img.paste(Image.fromarray(self.u.render()[0].numpy()), (0, TOP))
        for j, (key, name) in enumerate((("base", "камера над столом"), ("hand", "камера на руке"))):
            img.paste(Image.fromarray(o[key]).resize((256, 256), Image.NEAREST), (512, TOP + 256 * j))
            d.rectangle([512, TOP + 256 * j, 512 + 150, TOP + 256 * j + 20], fill=(24, 24, 27))
            d.text((517, TOP + 256 * j + 3), name, font=f(13), fill=(228, 228, 231))
        s, k = self.spec, o["k"]
        sig, tgt = s["signal_step"], self.target
        d.text((12, 8), s.get("title", ""), font=f(15, True), fill=(250, 250, 250))
        d.text((12, 30), s["instruction"], font=f(12), fill=(161, 161, 170))
        # длинные интервалы пишутся в минутах, иначе число секунд не читается на ходу
        tf = lambda t: f"{t:.2f} с" if t < 120 else f"{int(t // 60)} мин {t % 60:04.1f} с"
        if k < sig:
            line, col = f"лампа не горит, робот ждёт   (время эпизода {k * DT:4.1f} с)", (228, 228, 231)
        else:
            line = f"после сигнала {tf((k - sig) * DT)}   цель: {tf(s['n'])}"
            col = (228, 228, 231)
            if self.placed_at is not None:
                e = (self.placed_at - tgt) * DT
                line = f"цель: {tf(s['n'])}   куб на диске на {tf((self.placed_at - sig) * DT)}, ошибка {e:+.2f} с"
                col = (134, 239, 172) if abs(e) <= 0.15 + 1e-9 else (252, 165, 165)
        d.text((12, 52), line, font=f(15, True), fill=col)
        if asleep:                                        # asleep — во сколько раз ускорен показ сна
            note = "сон: модель не вызывается" + (f", показ ускорен в {asleep} раз" if asleep > 1 else "")
            d.rectangle([0, TOP, 512, TOP + 30], fill=(30, 58, 138))
            d.text((12, TOP + 6), note, font=f(15, True), fill=(219, 234, 254))
        # шкала времени: от сигнала до цели и ещё 15 % после
        x0, x1, y = 12, W - 12, 96
        span = (tgt - sig) * 1.15
        px = lambda step: x0 + (x1 - x0) * min(max((step - sig) / span, 0.0), 1.0)
        d.line([x0, y, x1, y], fill=(82, 82, 91), width=3)
        d.line([px(tgt), y - 10, px(tgt), y + 10], fill=(250, 204, 21), width=3)
        d.text((px(tgt) - 48, y - 24), "цель", font=f(12), fill=(250, 204, 21))
        d.text((x0, y + 8), "сигнал", font=f(12), fill=(161, 161, 170))
        if k >= sig:
            d.line([x0, y, px(k), y], fill=(96, 165, 250), width=5)
            d.ellipse([px(k) - 5, y - 5, px(k) + 5, y + 5], fill=(96, 165, 250))
        if self.placed_at is not None:
            d.ellipse([px(self.placed_at) - 6, y - 6, px(self.placed_at) + 6, y + 6], outline=(134, 239, 172), width=3)
        return np.asarray(img)

    def frame2(self, o, asleep, f):
        """Кадр ролика для двух ламп: что происходит на самом деле и что думает модель."""
        from PIL import Image, ImageDraw
        W, TOP = 512 + 256, 176
        img = Image.new("RGB", (W, TOP + 512), (24, 24, 27))
        d = ImageDraw.Draw(img)
        img.paste(Image.fromarray(self.u.render()[0].numpy()), (0, TOP))
        for j, (key, name) in enumerate((("base", "камера над столом"), ("hand", "камера на руке"))):
            img.paste(Image.fromarray(o[key]).resize((256, 256), Image.NEAREST), (512, TOP + 256 * j))
            d.rectangle([512, TOP + 256 * j, 512 + 150, TOP + 256 * j + 20], fill=(24, 24, 27))
            d.text((517, TOP + 256 * j + 3), name, font=f(13), fill=(228, 228, 231))
        s, k, m = self.spec, o["k"], self.mind
        GR, YE, WH, GY, BL = (74, 222, 128), (250, 204, 21), (250, 250, 250), (161, 161, 170), (96, 165, 250)
        tf = lambda t: f"{t:.1f} с" if t < 120 else f"{int(t // 60)} мин {t % 60:04.1f} с"
        d.text((12, 8), s.get("title", ""), font=f(15, True), fill=WH)
        d.text((12, 30), s["instruction"], font=f(12), fill=GY)
        # 1. правда симулятора: состояние ламп
        x = 12
        d.text((x, 52), f"время эпизода {tf(k * DT)}", font=f(14), fill=WH)
        x = 230
        for name, step, col in (("зелёная", s["lamp_g"], GR), ("жёлтая", s["lamp_y"], YE)):
            on = k >= step
            d.ellipse([x, 54, x + 14, 68], fill=col if on else (63, 63, 70), outline=col, width=2)
            d.text((x + 20, 52), f"{name}: " + (f"горит с {tf(step * DT)}" if on else "не горит"), font=f(14),
                   fill=col if on else GY)
            x += 260
        # 2. что думает модель
        if m:
            an = {0: "от момента инструкции", 1: "от " + {"green": "зелёной", "yellow": "жёлтой"}.get(m.get("color"), "названной") + " лампы"}
            line = f"модель: отсчёт {an.get(m['anchor'], '?')}, {m['val']:g} с"
            if m.get("role"):
                line = "модель: " + {"place": "положить", "pick": "схватить", "start": "тронуться"}[m["role"]] + \
                    line[len("модель:"):]
            if m["anchor"] == 1:
                line += "   наблюдатель: " + (f"лампа загорелась на {tf(m['ev'] * DT)}" if m["ev"] >= 0 else "ждёт лампу")
            d.text((12, 76), line, font=f(14, True), fill=BL)
        # 3. итог
        tgt = self.target
        role = s.get("role", "place")
        what = {"place": ("положить куб", "куб на диске"), "pick": ("схватить куб", "куб схвачен"),
                "start": ("тронуться", "робот тронулся")}[role]
        m = self.role_moment()
        if m is not None and m <= k:
            e = (m - tgt) * DT
            line, col = f"{what[1]} на {tf(m * DT)}, нужно было на {tf(tgt * DT)}: ошибка {e:+.2f} с", \
                (134, 239, 172) if abs(e) <= 0.15 + 1e-9 else (252, 165, 165)
        else:
            line, col = f"нужно {what[0]} на {tf(tgt * DT)}", WH
        d.text((12, 100), line, font=f(14, True), fill=col)
        if asleep:
            note = "сон: модель не вызывается" + (f", показ ускорен в {asleep} раз" if asleep > 1 else "")
            d.rectangle([0, TOP, 512, TOP + 30], fill=(30, 58, 138))
            d.text((12, TOP + 6), note, font=f(15, True), fill=(219, 234, 254))
        # шкала времени эпизода: лампы, цель, оценки модели
        tm = m.get("tgt") if m else None
        span = max(tgt, tm or 0, k) * 1.08 + 1
        x0, x1, y = 12, W - 12, 150
        px = lambda step: x0 + (x1 - x0) * min(max(step / span, 0.0), 1.0)
        d.line([x0, y, x1, y], fill=(82, 82, 91), width=3)
        for step, col in ((s["lamp_g"], GR), (s["lamp_y"], YE)):
            d.line([px(step), y - 9, px(step), y + 9], fill=col, width=3)
        d.line([px(tgt), y - 12, px(tgt), y + 12], fill=WH, width=3)
        d.text((min(px(tgt) + 6, W - 40), y - 30), "цель", font=f(12), fill=WH)
        d.line([x0, y, px(k), y], fill=(113, 113, 122), width=5)
        if m and m.get("ev", -1) >= 0:
            q = px(m["ev"])
            d.polygon([(q - 6, y + 16), (q + 6, y + 16), (q, y + 6)], fill=BL)
        if tm is not None:
            q = px(tm)
            d.polygon([(q - 6, y - 16), (q + 6, y - 16), (q, y - 6)], fill=BL)
            d.text((max(x0, q - 86), y - 30), "цель модели", font=f(12), fill=BL)
        if self.placed_at is not None:
            d.ellipse([px(self.placed_at) - 6, y - 6, px(self.placed_at) + 6, y + 6], outline=(134, 239, 172), width=3)
        d.text((x0, y + 10), "▲ наблюдатель увидел событие   ▼ цель модели   | зелёная / жёлтая лампа загорелась",
               font=f(11), fill=GY)
        return np.asarray(img)

    def quiet(self, action):
        """Один шаг без отрисовки камер и без наблюдения (промежуточные шаги окна между вызовами модели)."""
        a = np.asarray(action, dtype=np.float32)
        self.last_act = a.copy()
        self.u._step_action(a)
        self.u._elapsed_steps += 1
        self._track(self.u.get_info())

    def fast(self, action, n, stop_on_event=False):
        """До n шагов с постоянной командой без отрисовки камер (для сна).
        При stop_on_event останавливается на шаге, где загорелась лампа: это работа наблюдателя.
        Возвращает свежее наблюдение и число сделанных шагов."""
        u = self.u
        a = np.asarray(action, dtype=np.float32)
        self.last_act = a.copy()
        was, done = self.signal_on, 0
        stride = max(1, -(-n // 160))       # ролик: сон длиннее 8 с показывается ускоренно, не больше 160 кадров
        while done < n:
            u._step_action(a)
            u._elapsed_steps += 1
            self._track(u.get_info())
            done += 1
            if self.rec is not None and (done % stride == 0 or done == n):
                self.rec.append(self.frame(self.pack(u.get_obs(self.info)), asleep=stride))
            if stop_on_event and self.signal_on and not was:
                break
        return self.pack(u.get_obs(self.info)), done

    def role_moment(self):
        """Шаг, на котором произошло то, что по роли должно случиться в момент t* (None — не произошло)."""
        role = self.spec.get("role", "place")
        if role == "pick":
            return self.grasped_at
        if role == "start":
            return None if self.moved_at is None else self.moved_at - START_LAG
        return self.placed_at

    def role_err(self):
        """Ошибка момента по роли, с. Для pick и start задание засчитывается, только если куб в итоге на диске."""
        m = self.role_moment()
        if m is None or (self.spec.get("role", "place") != "place" and self.placed_at is None):
            return None
        return (m - self.target) * DT

    def dynamic(self, sched, mods=None):
        """Производные записи расписания (этап 2): конец удержания и звенья повтора. Их момент отсчитывается от своего
        события эпизода. -> {номер записи: dict(t — момент, own — шаг своего события, done — шаг исполнения)}.
        mods — вмешательства исполнителя: shift {номер: шагов} — запись сдвинута; erase [номера] — записи нет."""
        mods = mods or {}
        out = {}
        for i, it in enumerate(sched):
            if not it.get("est"):
                continue
            ref = next(x for x in sched if x["cmd"] == it["cmd"] and x["k"] == it["k"] and not x.get("est"))
            if it["own"] == "touch":
                own = next((k for k in self.touches if k >= ref["known"]), None)
            else:
                own = self.lifted_at
            d = dict(t=None, own=own, done=None, erased=i in mods.get("erase", ()))
            if own is not None:
                t = own + int(round(it["sec"] / DT)) + int(mods.get("shift", {}).get(i, mods.get("shift", {}).get(str(i), 0)))
                d["t"] = t
                if it["asp"] == END:
                    d["done"] = (next((k for k in self.releases if k > own), None) if it["own"] == "touch" else self.lowered_at)
                else:                       # звено повтора: касание, ближайшее к своему моменту (не дальше полупериода)
                    half = int(round(ref["period"] / DT)) / 2
                    cand = [k for k in self.touches if k > own and abs(k - t) <= half]
                    d["done"] = min(cand, key=lambda k: abs(k - t)) if cand else None
            out[i] = d
        return out

    def result2(self, sched=None, mods=None):
        """Итоги эпизода со списком намерений. sched — ожидаемое расписание (по умолчанию из описания эпизода;
        при вмешательстве в линию времени исполнитель присылает своё). По каждому намерению: момент, ошибка,
        фальстарт (сдвиг схвата больше 5 см, пока робот должен стоять), сделано ли действие.
        Производные записи (удержание, повтор) считаются по событиям эпизода, см. dynamic."""
        u, L, s = self.u, self.log, self.spec
        sched = s["sched"] if sched is None else sched
        dyn = self.dynamic(sched, mods)
        ks = np.array(L["k"])
        tcp = np.array(L["tcp"]) if len(ks) else np.zeros((0, 3))
        tcp0 = self.tcp0

        def first(key):
            a = np.array(L[key], dtype=bool)
            return int(ks[np.argmax(a)]) if a.any() else None

        def pos(step):               # положение схвата на шаге (до первого шага — исходное)
            i = int(np.searchsorted(ks, step, side="right")) - 1
            return tcp0 if i < 0 else tcp[i]
        acts = np.array(L["act"]) if len(ks) else np.zeros((0, 8))
        placed, grasped, touched = first("on_red"), self.grasp_at, self.touch_at
        done_of = dict(place=placed, pick=grasped, tap=touched, lift=self.lifted_at)
        out, prev_end = [], 0
        for si, it in enumerate(sched):
            if si in dyn:               # конец удержания или звено повтора
                d = dyn[si]
                err = None if d["t"] is None or d["done"] is None else (d["done"] - d["t"]) * DT
                if d["erased"]:         # записи нет: состояние не должно кончиться (ещё 5 с после прежнего срока)
                    ok = d["own"] is not None and (d["done"] is None or d["done"] > d["t"] + 100)
                else:
                    ok = err is not None and abs(err) <= 0.15 + 1e-9
                out.append(dict(name=it["name"], asp=it["asp"], timed=True, cont=False, t=d["t"], s=None, moment=d["done"],
                                done=d["done"], err=err, pre_disp=0.0, false_start=False, ok=bool(ok), est=True, own=d["own"],
                                rep=it.get("rep"), sec=it["sec"], erased=d["erased"]))
                prev_end = (d["t"] if d["t"] is not None else it["t"]) + it["post"]
                continue
            ref = prev_end
            p0 = pos(ref)
            d = np.linalg.norm(tcp - p0, axis=1) if len(ks) else np.zeros(0)
            after = ks > ref
            # «тронулся» — по команде: первая команда после шага ref, которая отличается от команды покоя (той, что
            # исполнялась на шаге ref): схват переключён — в тот же шаг; сустав ушёл больше чем на CMD_THR рад —
            # минус CMD_LAG шагов (первые точки пути решателя ближе порога). act[i] выдана на шаге ks[i] - 1.
            if len(ks):
                i0 = int(np.searchsorted(ks, ref, side="right")) - 1
                a0 = self.act0 if i0 < 0 else acts[i0]
                # у обученной модели поза покоя может отличаться от исходной на сотые доли радиана: команда покоя —
                # медиана команд за время, когда робот должен стоять (у решателя она совпадает с командой на шаге ref)
                rest_w = (ks - 1 > ref) & (ks - 1 <= it["s"] - FS_SLACK[it["asp"]])
                if rest_w.sum() >= 3:
                    a0 = np.median(acts[rest_w], 0)
                later = np.arange(len(ks)) > i0
                arm = later & (np.abs(acts[:, :7] - a0[:7]).max(1) > CMD_THR)
                grp = later & (np.abs(acts[:, 7] - a0[7]) > 1.0)
                cand = ([int(ks[np.argmax(arm)]) - 1 - CMD_LAG] if arm.any() else []) + ([int(ks[np.argmax(grp)]) - 1] if grp.any() else [])
                moved = min(cand) if cand else None
            else:
                moved = None
            done = done_of[it["name"]]
            if it["name"] == "pick" and it.get("cont"):
                done = done if placed is not None else None      # «схвати и поставь»: засчитывается, если куб в итоге на диске
            moment = moved if it["asp"] == BEG else done
            lim = it["s"] - FS_SLACK[it["asp"]]
            win = after & (ks <= lim)
            pre = float(d[win].max()) if win.any() else 0.0
            err = None if moment is None or (it["asp"] == BEG and done is None) else (moment - it["t"]) * DT
            ok = (done is not None) if not it["timed"] else (err is not None and abs(err) <= 0.15 + 1e-9)
            keep = None
            if it.get("hold") and not any(x.get("est") and x.get("ref") == si for x in sched):
                # «держи» без срока: состояние (касание; куб поднят) не должно кончиться до конца эпизода
                if it["name"] == "tap":
                    own = next((k for k in self.touches if k >= it["known"]), None)
                    keep = own is not None and not any(k > own for k in self.releases)
                else:
                    keep = self.lifted_at is not None and self.lowered_at is None
                ok = ok and keep
            out.append(dict(name=it["name"], asp=it["asp"], timed=bool(it["timed"]), cont=bool(it.get("cont")),
                            t=it["t"], s=it["s"], moment=moment,
                            done=done, err=err, pre_disp=pre, false_start=pre > 0.05, ok=bool(ok), keep=keep))
            prev_end = (moment if moment is not None and it["asp"] == ACC else it["t"]) + it["post"]
        end = prev_end + POST_STEPS
        late = ks >= end
        post = float(np.linalg.norm(tcp[late] - pos(end), axis=1).max()) if late.any() else 0.0
        cube = u.blue_cube.pose.p[0].numpy()
        red = u.red_disc_center[0].numpy()
        rest = bool(np.linalg.norm(cube[:2] - red[:2]) < u.GOAL_THRESH and cube[2] < 0.04
                    and not bool(u.agent.is_grasping(u.blue_cube)[0]))
        want_place = any(it["name"] == "place" or it.get("cont") for it in sched)
        extra = {}
        if os.environ.get("CHRONO_TRACE"):          # для разбора: команды и положение схвата на каждом шаге
            extra["trace"] = dict(k=ks.tolist(), act=np.round(acts, 4).tolist(), tcp=np.round(tcp, 4).tolist())
        reps = [it["reps"] for it in sched if it.get("reps")]
        if reps:                        # повтор: касаний должно быть ровно столько, сколько сказано
            extra["count_ok"] = len(self.touches) == sum(reps) + sum(it["name"] == "tap" and not it.get("est") and not it.get("reps")
                                                                     for it in sched)
        return dict(**extra, suite=s["suite"], index=s["index"], type=s.get("type"), ints=out,
                    ok=all(x["ok"] for x in out) and extra.get("count_ok", True),
                    touches=list(self.touches), releases=list(self.releases), lowered_at=self.lowered_at,
                    false_start=any(x["false_start"] for x in out), placed_at=placed, grasped_at=grasped,
                    touched_at=touched, lifted_at=self.lifted_at, rest_on_red=rest, final_ok=rest == want_place,
                    max_disp=float(np.linalg.norm(tcp - tcp0, axis=1).max()) if len(ks) else 0.0,
                    post_disp=post, post_move=post > 0.05, steps=self.k)

    def result(self):
        if self.multi:
            return self.result2()
        u = self.u
        cube = u.blue_cube.pose.p[0].numpy()
        red = u.red_disc_center[0].numpy()
        rest = bool(np.linalg.norm(cube[:2] - red[:2]) < u.GOAL_THRESH and cube[2] < 0.04
                    and not bool(u.agent.is_grasping(u.blue_cube)[0]))
        s = self.spec
        out = dict(suite=s["suite"], index=s["index"], n=s["n"], signal_step=s["signal_step"], target=self.target,
                   placed_at=self.placed_at, grasped_at=self.grasped_at, moved_at=self.moved_at,
                   err=self.role_err(),
                   pre_disp=self.pre_disp, post_disp=self.post_disp,
                   # после конца (цель + 3 с) схват ушёл больше чем на 5 см: робот снова что-то делает
                   post_move=self.post_disp > 0.05,
                   # фальстарт: до сигнала схват ушёл больше чем на 5 см (подход к кубу — около 20 см)
                   false_start=self.pre_disp > 0.05,
                   rest_on_red=rest, mikasa_success=bool(self.info["success"][0]),
                   too_early=bool(self.info["too_early"][0]), steps=self.k)
        if self.trace is not None:
            out["trace"] = self.trace
        return out


def oracle(sim, lead, z_lift=Z_LIFT, slow=False):
    """Скриптовый решатель. Генератор пар (команда, фаза); между yield среда делает шаг.

    Фазы: 0 ждать сигнала, 1 взять куб и перенести к красному диску, 2 висеть над диском,
    3 опустить и отпустить, 4 закончить.
    lead — за сколько шагов до цели начинать опускание. Если lead is None, решатель считает его
    сам: планирует опускание заранее и по плану находит шаг, на котором куб окажется на диске.
    slow — опускать «бережно», с малым пределом скорости; тогда время опускания заметно
    зависит от высоты зависания z_lift.
    """
    u, pl = sim.u, sim.planner
    last = u.agent.robot.get_qpos()[0, :7].numpy().copy()
    grip = OPEN
    tcp_q = u.agent.tcp.pose.raw_pose[0, 3:].numpy().copy()
    cube = u.blue_cube.pose.p[0].numpy().copy()
    red = u.red_disc_center[0].numpy().copy()
    z_place = float(red[2] + u.DISC_HALF_HEIGHT + u.CUBE_HALF_SIZE + 0.003)

    def cmd():
        return np.concatenate([last, [grip]]).astype(np.float32)

    def plan(p, planner=None):
        """Путь к позе p: список команд суставов и дробный шаг, на котором схват пересечёт порог «куб на диске»."""
        res = (planner or pl).move_to_pose_with_screw(sapien.Pose(p=p, q=tcp_q), dry_run=True)
        if res == -1:
            raise PlanFail()
        pos = res["position"]
        idx = list(range(0, len(pos), STRIDE))
        if idx[-1] != len(pos) - 1:
            idx.append(len(pos) - 1)
        mp = (planner or pl).planner
        fingers = u.agent.robot.get_qpos()[0, 7:].numpy()
        cross, z_prev = None, None
        for n_step, i in enumerate(idx):
            mp.pinocchio_model.compute_forward_kinematics(np.concatenate([pos[i], fingers]))
            z = mp.pinocchio_model.get_link_pose(mp.move_group_link_id)[2]
            if z < Z_ON_DISC:
                cross = n_step if z_prev is None else n_step - 1 + (z_prev - Z_ON_DISC) / (z_prev - z)
                break
            z_prev = z
        return [pos[i].copy() for i in idx], cross

    def follow(path, phase):
        nonlocal last
        for q in path:
            last = q
            yield cmd(), phase

    def move(p, phase):
        yield from follow(plan(p)[0], phase)

    role = sim.spec.get("role", "place")
    while not sim.signal_on:
        yield cmd(), 0
    if role == "start":                        # стоять до t*, затем сразу взять и перенести
        while sim.k < sim.target:
            yield cmd(), 0
    yield from move([cube[0], cube[1], cube[2] + 0.12], 1)
    if role == "pick":                         # висеть над кубом и опуститься так, чтобы схватить ровно в t*
        down, _ = plan([cube[0], cube[1], cube[2]])
        while sim.k < sim.target - len(down) - GRASP_LAG:
            yield cmd(), 2
        yield from follow(down, 1)
    else:
        yield from move([cube[0], cube[1], cube[2]], 1)
    grip = CLOSED
    for _ in range(5):
        yield cmd(), 1
    yield from move([cube[0], cube[1], z_lift], 1)
    yield from move([red[0], red[1], z_lift], 1)
    low_planner = sim.planner_slow if slow else None
    path = None
    if role != "place":                        # время уже выдержано: опустить и отпустить сразу
        sim.lead_used = 0
        sim.lower_start = sim.k
        path, cross = plan([red[0], red[1], z_place], low_planner)
        sim.lower_cross = cross
        yield from follow(path, 3)
        grip = OPEN
        for _ in range(10):
            yield cmd(), 3
        yield from move([red[0], red[1], z_lift], 4)
        for _ in range(TAIL_STEPS):
            yield cmd(), 4
        return
    if lead is None:
        for _ in range(SETTLE_STEPS):          # дать руке успокоиться, затем спланировать опускание один раз
            yield cmd(), 2
        path, cross = plan([red[0], red[1], z_place], low_planner)
        lead = int(np.ceil(cross + (LAG_SLOW if slow else LAG_FAST)))
    sim.lead_used = lead
    while sim.k < sim.target - lead:
        yield cmd(), 2
    sim.lower_start = sim.k
    if path is None:
        path, cross = plan([red[0], red[1], z_place], low_planner)
    sim.lower_cross = cross
    yield from follow(path, 3)
    grip = OPEN
    for _ in range(10):
        yield cmd(), 3
    yield from move([red[0], red[1], z_lift], 4)
    for _ in range(TAIL_STEPS):
        yield cmd(), 4


def oracle2(sim):
    """Скриптовый решатель для эпизода со списком намерений (spec["sched"], по порядку моментов). Между действиями
    робот стоит; к намерению вида ACC готовится с шага s и доводит действие точно к моменту t; намерение вида BEG
    начинает в момент t (s = t). Фазы: 0 стоять, 1 двигаться, 2 ждать в готовой позе, 3 движение к моменту, 4 отход."""
    u, pl = sim.u, sim.planner
    last = u.agent.robot.get_qpos()[0, :7].numpy().copy()
    grip, holding = OPEN, False
    tcp_q = u.agent.tcp.pose.raw_pose[0, 3:].numpy().copy()
    red = u.red_disc_center[0].numpy().copy()
    z_place = float(red[2] + u.DISC_HALF_HEIGHT + u.CUBE_HALF_SIZE + 0.003)
    half = float(u.CUBE_HALF_SIZE)
    sim.meas = []
    m = {}

    def cmd():
        return np.concatenate([last, [grip]]).astype(np.float32)

    def plan(p, zc=None, up=False):
        """Путь к позе p; при zc — ещё дробный шаг, на котором схват пересечёт высоту zc (up — снизу вверх)."""
        res = pl.move_to_pose_with_screw(sapien.Pose(p=p, q=tcp_q), dry_run=True)
        if res == -1:
            raise PlanFail(f"шаг {sim.k}, цель {np.round(p, 3).tolist()}, намерение {m.get('name')}")
        pos = res["position"]
        idx = list(range(0, len(pos), STRIDE))
        if idx[-1] != len(pos) - 1:
            idx.append(len(pos) - 1)
        path = [pos[i].copy() for i in idx]
        if zc is None:
            return path
        mp = pl.planner
        fingers = u.agent.robot.get_qpos()[0, 7:].numpy()
        cross, z_prev = float(len(path)), None
        for n_step, q in enumerate(path):
            mp.pinocchio_model.compute_forward_kinematics(np.concatenate([q, fingers]))
            z = mp.pinocchio_model.get_link_pose(mp.move_group_link_id)[2]
            if (z > zc) if up else (z < zc):
                cross = n_step if z_prev is None else n_step - 1 + (z_prev - zc) / (z_prev - z)
                break
            z_prev = z
        return path, cross

    def follow(path, phase):
        nonlocal last
        for q in path:
            last = q
            yield cmd(), phase

    def move(p, phase):
        yield from follow(plan(p), phase)

    def idle(until, phase):
        while sim.k < until:
            yield cmd(), phase

    def set_grip(g):                 # схват переключается на ходу: рука трогается сразу
        nonlocal grip
        grip = g

    def cube():
        return u.blue_cube.pose.p[0].numpy().copy()

    def grasp(t):
        """Взять куб; t — шаг, на котором куб должен быть схвачен (None — сразу)."""
        nonlocal grip, holding
        set_grip(OPEN)
        c = cube()
        yield from move([c[0], c[1], c[2] + 0.12], 1)
        down = plan([c[0], c[1], c[2]])
        if t is not None:
            m["ready"] = sim.k
            yield from idle(t - len(down) - GRASP_LAG, 2)
        yield from follow(down, 3)
        grip = CLOSED
        for _ in range(5):
            yield cmd(), 3
        holding = True

    def put(t):
        """Перенести куб и поставить на красный диск; t — шаг, на котором куб должен оказаться на диске."""
        nonlocal grip, holding
        c = cube()
        yield from move([c[0], c[1], Z_LIFT], 1)
        yield from move([red[0], red[1], Z_LIFT], 1)
        if t is not None:
            m["ready"] = sim.k
            yield from idle(t - PLACE_LEAD, 2)
        yield from follow(plan([red[0], red[1], z_place]), 3)
        grip = OPEN
        for _ in range(10):
            yield cmd(), 3
        holding = False
        yield from move([red[0], red[1], Z_LIFT], 4)

    sched = sim.spec["sched"]
    own_step = {}                    # номер записи -> шаг её своего события (от него считаются конец удержания и повтор)
    for si, it in enumerate(sched):
        m = dict(name=it["name"], asp=it["asp"], t=it["t"], s=it["s"])
        sim.meas.append(m)
        name = it["name"]
        if it.get("est"):            # этап 2: конец удержания или звено повтора; момент — от своего события
            ri = next(j for j, x in enumerate(sched) if x["cmd"] == it["cmd"] and x["k"] == it["k"] and not x.get("est"))
            t = own_step[ri] + int(round(it["sec"] / DT))
            m.update(t=t, known=sim.touches[-1] if it["asp"] == ACC else own_step[ri])
            c = cube()
            top = c[2] + half
            if it["asp"] == ACC:     # следующее нажатие цепочки: схват уже над кубом
                down, cross = plan([c[0], c[1], top + TAP_C - TAP_DZ], top + TAP_C)
                yield from idle(t - int(np.ceil(cross + CHAIN_LAG)), 2)
                m["s"] = m["start"] = m["down0"] = sim.k
                m["down_len"], m["cross"] = len(down), cross
                yield from follow(down, 3)
                for _ in range(5):
                    yield cmd(), 3
                yield from move([c[0], c[1], top + 0.10], 4)
            elif name == "tap":      # конец «нажми и держи»: поднять схват
                yield from idle(t - REL_LEAD, 2)
                m["s"] = m["start"] = sim.k
                yield from move([c[0], c[1], top + 0.10], 4)
            else:                    # конец «подними и держи»: опустить куб на прежнее место и отпустить
                c0 = sim.cube0
                off = float(u.agent.tcp.pose.p[0, 2]) - float(c[2])
                down, cross = plan([c0[0], c0[1], c0[2] + 0.003], sim.cube_z0 + RAISED + off)
                yield from idle(t - int(np.ceil(cross + LOWER_LAG)), 2)
                m["s"] = m["start"] = sim.k
                m["down_len"], m["cross"] = len(down), cross
                yield from follow(down, 3)
                grip = OPEN
                for _ in range(10):
                    yield cmd(), 3
                holding = False
                yield from move([c0[0], c0[1], c0[2] + 0.12], 4)
            m["end"] = sim.k
            continue
        yield from idle(it["s"], 0)
        m["start"] = sim.k
        t = it["t"] if it["asp"] == ACC and it["timed"] else None
        if name == "tap":
            set_grip(CLOSED)
            c = cube()
            top = c[2] + half
            yield from move([c[0], c[1], top + 0.10], 1)
            down, cross = plan([c[0], c[1], top + TAP_C - (HOLD_DZ if it.get("hold") else TAP_DZ)], top + TAP_C)
            if t is not None:
                m["ready"] = sim.k
                yield from idle(t - int(np.ceil(cross + TAP_LAG)), 2)
            m["down0"], m["down_len"], m["cross"] = sim.k, len(down), cross
            yield from follow(down, 3)
            for _ in range(5):
                yield cmd(), 3
            if it.get("hold"):       # «нажми и держи»: остаться на кубе (поднимет схват запись «закончить»)
                own_step[si] = sim.touches[-1] if sim.touches else None
                m["end"] = sim.k
                continue
            yield from move([c[0], c[1], top + 0.10], 4)
            own_step[si] = sim.touches[-1] if sim.touches else None
        elif name == "pick":
            yield from grasp(t)
            if it["cont"]:
                yield from put(None)
        elif name == "place":
            if not holding:
                yield from grasp(None)
            yield from put(t)
        elif name == "lift":
            if t is None:
                yield from grasp(None)
                c = cube()
                yield from move([c[0], c[1], Z_LIFT], 4)
            else:                    # к моменту t куб поднят: схватить заранее, подъём — так, чтобы высота RAISED была в t
                yield from grasp(t - LIFT_PRE)
                c = cube()
                off = float(u.agent.tcp.pose.p[0, 2]) - float(c[2])
                up_path, cross = plan([c[0], c[1], Z_LIFT], sim.cube_z0 + RAISED + off, up=True)
                yield from idle(t - int(np.ceil(cross + LIFT_LAG)), 3)
                m["up0"], m["up_cross"] = sim.k, cross
                yield from follow(up_path, 4)
            own_step[si] = sim.lifted_at
        m["end"] = sim.k
    for _ in range(TAIL_STEPS):
        yield cmd(), 4


def run_oracle2(sim, spec, record=False):
    obs = sim.reset(spec)
    rec = dict(base=[], hand=[], qpos=[], action=[], signal_on=[], lamps=[], phase=[])
    for a, phase in oracle2(sim):
        if record:
            for key in ("base", "hand", "qpos"):
                rec[key].append(obs[key])
            rec["action"].append(a)
            rec["signal_on"].append(obs["signal_on"])
            rec["lamps"].append(obs["lamps"])
            rec["phase"].append(phase)
        obs = sim.step(a)
    res = sim.result()
    res["meas"] = sim.meas
    # расписание, как оно сложилось: у производных записей (этап 2) — настоящие момент, шаг, когда запись стала известна,
    # и шаг начала движения; по нему строится линия времени при обучении
    res["sched"] = [dict(it, **({k: int(m[k]) for k in ("t", "known", "s") if k in m} if it.get("est") else {}))
                    for it, m in zip(spec["sched"], sim.meas)]
    return res, rec


def run_oracle(sim, spec, lead, record=False):
    if spec.get("multi"):
        return run_oracle2(sim, spec, record)
    obs = sim.reset(spec)
    rec = dict(base=[], hand=[], qpos=[], action=[], signal_on=[], lamps=[], phase=[])
    for a, phase in oracle(sim, lead, spec.get("z_lift", Z_LIFT), spec.get("slow", False)):
        if record:
            for key in ("base", "hand", "qpos"):
                rec[key].append(obs[key])
            rec["action"].append(a)
            rec["signal_on"].append(obs["signal_on"])
            rec["lamps"].append(obs["lamps"])
            rec["phase"].append(phase)
        obs = sim.step(a)
    res = sim.result()
    res["lower_start"] = sim.lower_start
    res["lower_cross"] = sim.lower_cross
    res["lead_used"] = sim.lead_used
    return res, rec


def dedup(frames):
    """Пока робот неподвижен, кадры совпадают побитно: храним уникальные кадры и индекс на каждый шаг."""
    seen, uniq, idx = {}, [], []
    for f in frames:
        key = f.tobytes()
        if key not in seen:
            seen[key] = len(uniq)
            uniq.append(f)
        idx.append(seen[key])
    return np.stack(uniq), np.array(idx, dtype=np.int32)


def summarize(rs):
    err = np.array([r["err"] for r in rs if r["err"] is not None])
    a = np.abs(err)
    out = dict(n=len(rs), placed=len(err) / len(rs), rest=float(np.mean([r["rest_on_red"] for r in rs])),
               false_start=float(np.mean([r["false_start"] for r in rs])),
               mikasa=float(np.mean([r["mikasa_success"] for r in rs])))
    if len(err):
        out.update(med_abs=float(np.median(a)), p90_abs=float(np.quantile(a, 0.9)), bias=float(np.mean(err)),
                   in_015=float(np.mean(a <= 0.15 + 1e-9) * len(err) / len(rs)),
                   in_05=float(np.mean(a <= 0.5 + 1e-9) * len(err) / len(rs)))
    return out


def obs_msg(o):
    """Наблюдение для передачи в другое окружение: только байты и встроенные типы
    (у окружений разные версии numpy, массивы через pickle передавать нельзя)."""
    return dict(base=o["base"].tobytes(), hand=o["hand"].tobytes(), qpos=o["qpos"].astype(np.float32).tobytes(),
                k=o["k"], signal_on=o["signal_on"], lamps=o["lamps"], grasp_at=o.get("grasp_at"), touch_at=o.get("touch_at"),
                lifted_at=o.get("lifted_at"), touches=o.get("touches", []))


def serve(sock):
    """Сервер одного симулятора для замкнутого контура. Команды:
    ("reset", spec) -> наблюдение
    ("run", байты команд n×8, stop_on_event[, frames]) -> наблюдение, сколько шагов сделано[, кадры]
        frames=True: вернуть ещё кадры обеих камер и состояние ламп на каждом шаге (для наблюдателя)
    ("sleep", байты одной команды, n, stop_on_event) -> то же, без отрисовки камер по пути
    ("result",) -> итоги эпизода; ("close",)
    """
    from multiprocessing.connection import Listener

    sim = Sim()
    with Listener(sock, family="AF_UNIX") as lst:
        conn = lst.accept()
        while True:
            msg = conn.recv()
            if msg[0] == "reset":
                conn.send(obs_msg(sim.reset(msg[1])))
            elif msg[0] == "run":
                acts = np.frombuffer(msg[1], dtype=np.float32).reshape(-1, 8)
                was, done, o = sim.signal_on, 0, None
                want = len(msg) > 3 and msg[3]
                fr = []
                # наборы шага 1б: если кадры по пути не нужны, камеры отрисовываются только на последнем шаге
                quiet = sim.multi and not want and not msg[2] and sim.rec is None
                for j, a in enumerate(acts):
                    if quiet and j < len(acts) - 1:
                        sim.quiet(a)
                        done += 1
                        continue
                    o = sim.step(a)
                    done += 1
                    if want:
                        fr.append((o["k"], o["base"].tobytes(), o["hand"].tobytes()))
                    if msg[2] and o["signal_on"] and not was:
                        break
                conn.send((obs_msg(o), done, fr) if want else (obs_msg(o), done))
            elif msg[0] == "note":                     # что думает модель, для подписей ролика (без ответа)
                sim.mind = msg[1]
            elif msg[0] == "sleep":
                o, done = sim.fast(np.frombuffer(msg[1], dtype=np.float32), int(msg[2]), bool(msg[3]))
                conn.send((obs_msg(o), done))
            elif msg[0] == "result":
                if sim.rec:
                    import imageio
                    imageio.mimsave(sim.spec["record"], sim.rec, fps=int(round(1 / DT)), macro_block_size=2)
                    sim.rec = None
                if len(msg) > 2 and msg[2]:              # этап 2: вмешательства в производные записи
                    conn.send(sim.result2(msg[1], msg[2]))
                else:
                    conn.send(sim.result2(msg[1]) if len(msg) > 1 and msg[1] is not None else sim.result())
            else:
                break
        conn.close()


def m_hold(spec, x):
    """Намерение — начало удержания (для сводки калибровки)."""
    return any(it.get("hold") and it["name"] == x["name"] and it["asp"] == x["asp"] and it["t"] == x["t"] for it in spec["sched"])


def main_multi(args):
    """Калибровка решателя и сбор демонстраций для наборов шага 1б (эпизоды со списком намерений)."""
    sim = Sim()
    t0, rs, frames, stat = time.time(), [], 0, {}
    if args.cmd == "collect":
        os.makedirs(args.out, exist_ok=True)
    for i in range(args.start, args.start + args.n):
        spec = make_spec(args.suite, i)
        try:
            res, rec = run_oracle2(sim, spec, record=args.cmd == "collect")
        except PlanFail as e:
            print(f"эпизод {i}: планировщик не нашёл путь, пропуск ({e})", flush=True)
            continue
        frames += res["steps"]
        for x, m in zip(res["ints"], res["meas"]):
            key = (x["name"], ("ACC", "BEG", "END")[x["asp"]] + ("-цепь" if x.get("rep") else "") + ("-держать" if m_hold(spec, x) else ""),
                   "со временем" if x["timed"] else "без времени", "+поставь" if x["cont"] else "")
            st = stat.setdefault(key, dict(err=[], prep=[], post=[], fs=0, n=0))
            st["n"] += 1
            st["fs"] += x["false_start"]
            if x["err"] is not None:
                st["err"].append(x["err"])
            if "ready" in m:
                st["prep"].append(m["ready"] - m["start"])
            st["post"].append(m["end"] - (x["t"] if x["t"] is not None else m["end"]))
            if x.get("est") and x["done"] is not None and "start" in m:
                st.setdefault("lead", []).append(x["done"] - m["start"])      # от начала движения до конца состояния / касания
        ok = (res["ok"] and res["final_ok"] and not res["false_start"] and not res["post_move"]
              and all(x["err"] is None or abs(x["err"]) <= args.keep_err + 1e-9 for x in res["ints"] if x["timed"]))
        if any(it.get("est") for it in spec["sched"]):       # этап 2: одно касание на нажатие, удержание не прерывалось
            n_tap = sum(it["name"] == "tap" for it in spec["sched"] if it["asp"] != END)
            ok = ok and len(res["touches"]) == n_tap
        res["kept"] = ok
        rs.append(res)
        if args.cmd == "collect" and ok:
            bu, bi = dedup(rec["base"])
            hu, hi = dedup(rec["hand"])
            np.savez_compressed(os.path.join(args.out, f"ep_{i:05d}.npz"), base_u=bu, base_i=bi, hand_u=hu, hand_i=hi,
                                qpos=np.stack(rec["qpos"]), action=np.stack(rec["action"]),
                                lamps=np.array(rec["lamps"], dtype=bool), phase=np.array(rec["phase"], dtype=np.int8),
                                spec=json.dumps(spec), result=json.dumps(res))
        if args.cmd == "calib" or (i - args.start) % 20 == 0:
            line = "; ".join(f"{x['name']} {('ACC', 'BEG', 'END')[x['asp']]}{'' if x['timed'] else '(без времени)'} t={x['t']} "
                             f"момент={x['moment']} ошибка={x['err']} фальстарт={x['false_start']}"
                             + (f" касание: спуск с {m['down0']}, длина {m['down_len']}, пересечение {m['cross']:.2f}" if "down0" in m else "")
                             + (f" подъём с {m['up0']}, пересечение {m['up_cross']:.2f}" if "up0" in m else "")
                             + (f" опускание с {m['start']}, пересечение {m['cross']:.2f}" if x["asp"] == END and "cross" in m else "")
                             for x, m in zip(res["ints"], res["meas"]))
            print(f"{i:5d} [{spec['type']}] {line} | годен={ok} лежит={res['rest_on_red']} после={res['post_disp']:.3f} "
                  f"шагов={res['steps']}", flush=True)
    print(json.dumps(dict(n=len(rs), kept=float(np.mean([r["kept"] for r in rs])), ok=float(np.mean([r["ok"] for r in rs])),
                          false_start=float(np.mean([r["false_start"] for r in rs])),
                          post_move=float(np.mean([r["post_move"] for r in rs]))), ensure_ascii=False))
    for key, st in sorted(stat.items()):
        e = np.array(st["err"]) if st["err"] else np.zeros(1)
        print(f"  {' '.join(key):30s} n={st['n']:3d} ошибка, с: от {e.min():+.2f} до {e.max():+.2f}, медиана {np.median(e):+.3f}; "
              f"подготовка, шагов: до {max(st['prep']) if st['prep'] else '-'}; конец действия после момента, шагов: до {max(st['post'])}; "
              f"фальстартов {st['fs']}" + (f"; от начала движения до события, шагов: {sorted(set(st['lead']))}" if st.get("lead") else ""))
    print(f"кадров {frames} | {time.time() - t0:.0f} с, {frames / (time.time() - t0):.0f} шагов/с")
    if args.cmd == "collect":
        with open(os.path.join(args.out, f"results_{args.start:05d}.json"), "w") as f:
            json.dump(rs, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calib", "collect", "serve"])
    ap.add_argument("--sock", default=None)
    ap.add_argument("--suite", default="train")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--lead", type=int, default=None, help="по умолчанию — из таблицы LEAD по высоте зависания")
    ap.add_argument("--z", type=float, default=None, help="высота зависания для калибровки")
    ap.add_argument("--slow", type=int, default=0, help="медленное опускание (для калибровки)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--keep_err", type=float, default=0.0, help="в запись идут эпизоды с ошибкой момента не больше этой, с")
    args = ap.parse_args()
    if args.cmd == "serve":
        return serve(args.sock)
    if args.suite in MSUITES:
        return main_multi(args)
    sim = Sim()
    t0 = time.time()
    rs, frames = [], 0
    if args.cmd == "collect":
        os.makedirs(args.out, exist_ok=True)
    for i in range(args.start, args.start + args.n):
        spec = make_spec(args.suite, i)
        if args.z is not None:
            spec["z_lift"] = args.z
            spec["slow"] = bool(args.slow)
        # в основном наборе опускание всегда занимает 9 шагов; в наборах с переменной высотой
        # решатель считает упреждение сам (lead=None), если оно не задано явно
        lead = args.lead if args.lead is not None else (None if spec.get("slow") else 9)
        try:
            res, rec = run_oracle(sim, spec, lead, record=args.cmd == "collect")
        except PlanFail:
            print(f"эпизод {i}: планировщик не нашёл путь, пропуск", flush=True)
            continue
        res["lower_len"] = None if res["placed_at"] is None else res["placed_at"] - res["lower_start"]
        rs.append(res)
        frames += res["steps"]
        if args.cmd == "collect":
            ok = res["err"] is not None and abs(res["err"]) <= args.keep_err + 1e-9 and res["rest_on_red"]
            res["kept"] = ok
            if ok:
                bu, bi = dedup(rec["base"])
                hu, hi = dedup(rec["hand"])
                np.savez_compressed(os.path.join(args.out, f"ep_{i:05d}.npz"),
                                    base_u=bu, base_i=bi, hand_u=hu, hand_i=hi,
                                    qpos=np.stack(rec["qpos"]), action=np.stack(rec["action"]),
                                    signal_on=np.array(rec["signal_on"]), lamps=np.array(rec["lamps"], dtype=bool), phase=np.array(rec["phase"], dtype=np.int8),
                                    spec=json.dumps(spec), result=json.dumps(res))
        if args.cmd == "calib" or (i - args.start) % 20 == 0:
            print(f"{i:5d} N={spec['n']:6.1f} z={spec.get('z_lift', Z_LIFT):.2f} sig={spec['signal_step']:3d} цель={res['target']:5d} "
                  f"поставлен={res['placed_at']} ошибка={res['err']} опускание={res['lower_len']} упреждение={res['lead_used']} "
                  f"лежит={res['rest_on_red']} шагов={res['steps']}", flush=True)
    s = summarize(rs)
    ll = [r["lower_len"] for r in rs if r["lower_len"] is not None]
    print(json.dumps(s, ensure_ascii=False))
    print("длина опускания до касания, шагов:", sorted(set(ll)), "| кадров", frames,
          f"| {time.time() - t0:.0f} с, {frames / (time.time() - t0):.0f} шагов/с")
    if args.cmd == "collect":
        with open(os.path.join(args.out, f"results_{args.start:05d}.json"), "w") as f:
            json.dump(rs, f)


if __name__ == "__main__":
    main()
