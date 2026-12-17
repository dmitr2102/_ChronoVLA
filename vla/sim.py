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
from common import DT, make_spec  # noqa: E402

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
        self.rec = [] if spec.get("record") else None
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

    def _track(self, info):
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
                    k=self.k, signal_on=self.signal_on, lamps=self.lamps)

    def step(self, action):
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

    def fast(self, action, n, stop_on_event=False):
        """До n шагов с постоянной командой без отрисовки камер (для сна).
        При stop_on_event останавливается на шаге, где загорелась лампа: это работа наблюдателя.
        Возвращает свежее наблюдение и число сделанных шагов."""
        u = self.u
        a = np.asarray(action, dtype=np.float32)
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

    def result(self):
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


def run_oracle(sim, spec, lead, record=False):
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
                k=o["k"], signal_on=o["signal_on"], lamps=o["lamps"])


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
                for a in acts:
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
                conn.send(sim.result())
            else:
                break
        conn.close()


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
