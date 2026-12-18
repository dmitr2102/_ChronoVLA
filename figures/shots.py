"""Снимки сцены: что делает робот в эпизоде. Нужен симулятор (окружение chronovla-sim, одна копия сцены).

  solver <набор> <номер> <имя> --at "<шаги>"      эпизод скриптового решателя (наборы m*, vla/tasks.py)
  replay <файл результата> <номер> <имя> --at "<шаги>"
        эпизод модели: команды рукам берутся из файла проверки, записанного с переменной CHRONO_TRACE=1
        (eval2.py … --tag _smoke_trace), и повторяются в симуляторе шаг за шагом

Шаги задаются выражениями через запятую: cmd — приход первой команды, lg и ly — загорание зелёной и жёлтой ламп,
s0, t0, s1, t1 — начало подготовки и момент первого и второго намерения, grasp, touch, lift, place — шаги событий
(схват закрылся на кубе, касание, куб поднят, куб на диске), end — конец эпизода. Пример: "t0-60,t0-12,t0,t0+30".
Этап 2 (удержание и повтор): release — конец первого касания, lower — куб опустился ниже +5 см, touch1, touch2, … —
шаги касаний по порядку (touch1 совпадает с touch).

Снимки кладутся в figures/shots/<имя>/: side_<шаг>.jpg — вид со стороны (512×512), base_<шаг>.png и
hand_<шаг>.png — то, что видит модель (камера над столом и камера на руке, 128×128), meta.json — команда,
расписание, события, откуда взят эпизод и probe: на каждом снятом шаге положение схвата (tcp) и куба (cube, центр),
расстояние между ними (dist; dxy — по горизонтали, dz — высота схвата над центром куба), раскрытие схвата (fingers —
сумма положений двух пальцев, м; около 0,08 — открыт, около 0 — закрыт). Полосы из этих снимков собирает figures/make.py (figs_shots.py).

  cd vla && PYTHONNOUSERSITE=1 env -u PYTHONPATH ~/miniconda3/envs/chronovla-sim/bin/python -W ignore ../figures/shots.py solver …
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "vla"))


def names_of(spec, ev, T):
    n = dict(cmd=spec["cmds"][0]["at"], lg=spec["lamp_g"], ly=spec["lamp_y"], end=T, **ev)
    for i, it in enumerate(spec["sched"]):
        n[f"s{i}"], n[f"t{i}"] = it["s"], it["t"]
    return n


def steps_of(at, names, T):
    out = []
    for expr in at.split(","):
        v = eval(expr, {}, {k: v for k, v in names.items() if v is not None})   # noqa: S307 — выражения пишет автор запуска
        out.append(int(min(max(1, v), T)))
    return out


def events(res):
    ev = dict(grasp=res["grasped_at"], touch=res["touched_at"], lift=res["lifted_at"], place=res["placed_at"])
    if "touches" in res:                    # этап 2: все касания, конец первого касания, куб опущен
        ev.update(release=(res["releases"] or [None])[0], lower=res["lowered_at"])
        ev.update({f"touch{i + 1}": k for i, k in enumerate(res["touches"])})
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["solver", "replay"])
    ap.add_argument("src", help="набор (solver) или файл результата проверки (replay)")
    ap.add_argument("index", type=int)
    ap.add_argument("name")
    ap.add_argument("--at", required=True)
    args = ap.parse_args()
    from PIL import Image

    import sim as S
    from tasks import make_spec_m

    sim = S.Sim()
    if args.mode == "solver":
        spec = make_spec_m(args.src, args.index)
        acts = []
        sim.reset(spec)
        for a, _ in S.oracle2(sim):                      # первый проход: команды решателя и события
            acts.append(np.asarray(a, dtype=np.float32))
            sim.quiet(a)
        rec = sim.result()
        source = f"скриптовый решатель, набор {args.src}, эпизод {args.index}"
    else:
        d = json.load(open(args.src))
        rec = next(e for e in d["episodes"] if e["index"] == args.index)
        assert "trace" in rec, "в файле нет команд по шагам: проверку нужно запускать с CHRONO_TRACE=1"
        spec = make_spec_m(rec["suite"], args.index)
        acts = [np.asarray(a, dtype=np.float32) for a in rec["trace"]["act"]]
        source = f"модель {d['summary']['ckpt']}, файл {os.path.relpath(args.src, os.path.dirname(HERE))}, эпизод {args.index}"
    T = len(acts)
    ev = events(rec)
    steps = steps_of(args.at, names_of(spec, ev, T), T)
    out = os.path.join(HERE, "shots", args.name)
    os.makedirs(out, exist_ok=True)
    sim.reset(spec)
    probe = {}
    for k, a in enumerate(acts, start=1):                # повтор тех же команд со снимками на нужных шагах
        if k in steps:
            o = sim.step(a)
            u = sim.u
            tcp, cube = u.agent.tcp.pose.p[0].numpy(), u.blue_cube.pose.p[0].numpy()
            probe[k] = dict(tcp=np.round(tcp, 4).tolist(), cube=np.round(cube, 4).tolist(),
                            dist=round(float(np.linalg.norm(tcp - cube)), 4), dxy=round(float(np.linalg.norm(tcp[:2] - cube[:2])), 4),
                            dz=round(float(tcp[2] - cube[2]), 4), fingers=round(float(u.agent.robot.get_qpos()[0, 7:].sum()), 4))
            Image.fromarray(sim.u.render()[0].numpy()).save(os.path.join(out, f"side_{k:05d}.jpg"), quality=92)
            Image.fromarray(o["base"]).save(os.path.join(out, f"base_{k:05d}.png"))
            Image.fromarray(o["hand"]).save(os.path.join(out, f"hand_{k:05d}.png"))
        else:
            sim.quiet(a)
    again = events(sim.result())
    drift = {k: (ev[k], again[k]) for k in ev if ev[k] != again[k]}
    meta = dict(name=args.name, source=source, suite=spec["suite"], index=args.index, instruction=spec["instruction"],
                clean=[c["clean"] for c in spec["cmds"]], lamp_g=spec["lamp_g"], lamp_y=spec["lamp_y"], steps=steps, at=args.at,
                sched=[dict(name=it["name"], asp=it["asp"], timed=it["timed"], anchor=it["anchor"], sec=it["sec"], s=it["s"], t=it["t"])
                       for it in spec["sched"]],
                events=ev, events_replayed=again, total_steps=T, probe=probe)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"{args.name}: шаги {steps}; команда: {spec['instruction']}")
    print("   события:", ev, "| при повторе отличаются:" if drift else "| при повторе те же", drift or "")


if __name__ == "__main__":
    main()
