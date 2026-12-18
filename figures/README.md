# Картинки с результатами

Каждая картинка построена скриптом из файлов результатов и может быть пересобрана:
`PYTHONNOUSERSITE=1 env -u PYTHONPATH ~/miniconda3/envs/chronovla-sim/bin/python figures/make.py`.
Этот файл тоже собирает скрипт — править описания нужно в `figures/figs_*.py`, а не здесь.

Имя картинки начинается с номера раздела `RESULTS.md`, к которому она относится. Цвет закреплён за моделью и не
меняется от картинки к картинке; серым нарисованы контроли и нижние границы. «В момент» — ошибка момента не больше
0,15 с, если не сказано иное.

| Картинка | Что на ней | Раздел |
|---|---|---|
| [`r01_1_toy_time_input.png`](#r01_1_toy_time_input) | Игрушечный мир: пять способов подать время генератору действий | RESULTS.md, раздел 1 |
| [`r01_2_toy_long_wait.png`](#r01_2_toy_long_wait) | Игрушечный мир: долгое ожидание — сон по записи и насыщение кодирования | RESULTS.md, раздел 1 |
| [`r02_1_smolvla_time_input.png`](#r02_1_smolvla_time_input) | SmolVLA, одна лампа: линия времени против других способов подать время | RESULTS.md, раздел 2 |
| [`r02_2_smolvla_sleep.png`](#r02_2_smolvla_sleep) | SmolVLA, одна лампа: ожидание со сном и без | RESULTS.md, раздел 2 |
| [`r03_1_two_lamps_self.png`](#r03_1_two_lamps_self) | SmolVLA, две лампы: модель сама строит линию времени | RESULTS.md, раздел 3 |
| [`r04_1_intent_roles.png`](#r04_1_intent_roles) | SmolVLA, две лампы: роли намерения «положить», «схватить», «тронуться» | RESULTS.md, раздел 4 |
| [`r05_1_interventions_stage0.png`](#r05_1_interventions_stage0) | Этап 0: вмешательство в линию времени | RESULTS.md, раздел 5 |
| [`r06_1_false_starts_by_wait.png`](#r06_1_false_starts_by_wait) | Этап 0: доля фальстартов растёт с длительностью ожидания; со сном их нет | RESULTS.md, раздел 6 |
| [`r07_1_arm_drift.png`](#r07_1_arm_drift) | Этап 0: как движется рука, пока робот без сна ждёт события | RESULTS.md, раздел 7 |
| [`r07_2_sleep_fix.png`](#r07_2_sleep_fix) | Этап 0: сон на ролях «схватить» и «тронуться» — исправление исполнителя | RESULTS.md, раздел 7 |
| [`r08_1_parser_heldout.png`](#r08_1_parser_heldout) | Шаг 1а: доля команд, разобранных целиком, на группах подбора и на итоговых группах | RESULTS.md, раздел 8 и «Дополнение» |
| [`r08_2_parser_binding.png`](#r08_2_parser_binding) | Шаг 1а: привязка числа и события к действию против правила «по порядку» | RESULTS.md, раздел 8 и «Дополнение» |
| [`r09_1_tl2_vs_control.png`](#r09_1_tl2_vs_control) | Шаг 1б: модель со списком записей против обычной SmolVLA | RESULTS.md, раздел 9 |
| [`r09_2_interventions.png`](#r09_2_interventions) | Шаг 1б: вмешательство в линию времени | RESULTS.md, раздел 9 |
| [`r09_3_executor_rule.png`](#r09_3_executor_rule) | Шаг 1б: три правила «стоять» у исполнителя на одних и тех же весах | RESULTS.md, раздел 9 |
| [`r09_4_second_run.png`](#r09_4_second_run) | Шаг 1б: два запуска обучения одной и той же модели | RESULTS.md, раздел 9 |
| [`r10_1_addon_vs_joint.png`](#r10_1_addon_vs_joint) | Шаг 1в: время как надстройка над замороженным умением | RESULTS.md, раздел 10 |
| [`r10_2_lift_transfer.png`](#r10_2_lift_transfer) | Шаг 1в: перенос времени на действие «подними куб» | RESULTS.md, раздел 10 |
| [`r10_3_begin_minus_duration.png`](#r10_3_begin_minus_duration) | Шаг 1в: «выполнить к моменту» — выученное поведение против «начать за длительность действия» | RESULTS.md, раздел 10 |
| [`r10_4_training_loss.png`](#r10_4_training_loss) | Шаг 1в: потеря при обучении трёх моделей на одних и тех же демонстрациях | RESULTS.md, раздел 10 |
| [`r10_5_heldout_tap.png`](#r10_5_heldout_tap) | Шаг 1в: надстройка без примеров «нажми» со временем | RESULTS.md, раздел 10 |
| [`r10_6_addon_second_run.png`](#r10_6_addon_second_run) | Шаг 1в: два запуска обучения надстройки с адаптерами | RESULTS.md, раздел 10 |
| [`r11_1_parse_hold_repeat.png`](#r11_1_parse_hold_repeat) | Шаг 2а: разбор команд с удержанием и повтором | RESULTS.md, раздел 11 |
| [`r11_2_hold_repeat_robot.png`](#r11_2_hold_repeat_robot) | Шаг 2а: удержание и повтор на роботе | RESULTS.md, раздел 11 |
| [`r11_3_hold_repeat_precision.png`](#r11_3_hold_repeat_precision) | Шаг 2а: точность конца удержания и нажатий повтора | RESULTS.md, раздел 11 |
| [`r11_4_hold_wording.png`](#r11_4_hold_wording) | Шаг 2а: удержание при незнакомой формулировке действия | RESULTS.md, раздел 11 |
| [`r11_5_hold_interventions.png`](#r11_5_hold_interventions) | Шаг 2а: вмешательство в запись «закончить к моменту» | RESULTS.md, раздел 11 |
| [`r11_6_hold_repeat_scale.png`](#r11_6_hold_repeat_scale) | Шаг 2а: масштаб удержания и повтора | RESULTS.md, раздел 11 |
| [`r11_7_repeat_model_vs_code.png`](#r11_7_repeat_model_vs_code) | Шаг 2а: повтор — модель и код исполнителя | RESULTS.md, раздел 11, «Проверка после сессии» |
| [`s01_scene.png`](#s01_scene) | Сцена, в которой работает робот, и что видит модель | RESULTS.md, разделы 3 и 9 |
| [`s02_actions.png`](#s02_actions) | Действия робота по командам без времени | RESULTS.md, разделы 9 и 10 |
| [`s03_place_by_moment.png`](#s03_place_by_moment) | Шаг 1б: модель ставит куб в назначенный момент | RESULTS.md, раздел 9 |
| [`s04_lift_three_models.png`](#s04_lift_three_models) | Шаг 1в: три модели исполняют «подними куб» к назначенному моменту | RESULTS.md, раздел 10 |
| [`s05_two_intents.png`](#s05_two_intents) | Шаг 1б: одна команда с двумя намерениями | RESULTS.md, раздел 9 |
| [`s06_heldout_tap.png`](#s06_heldout_tap) | Шаг 1в: «нажми» со временем у надстройки без таких примеров в обучении | RESULTS.md, раздел 10 |
| [`s07_hold_lift.png`](#s07_hold_lift) | Шаг 2а: модель держит куб поднятым заданное время | RESULTS.md, раздел 11 |
| [`s08_hold_press.png`](#s08_hold_press) | Шаг 2а: модель держит куб нажатым заданное время | RESULTS.md, раздел 11 |
| [`s09_repeat.png`](#s09_repeat) | Шаг 2а: модель нажимает на куб с заданным периодом | RESULTS.md, раздел 11 |
| [`s10_hold_press_unseen_wording.png`](#s10_hold_press_unseen_wording) | Шаг 2а: срыв удержания при незнакомой формулировке действия | RESULTS.md, раздел 11 |

## r01_1_toy_time_input

![Игрушечный мир: пять способов подать время генератору действий](r01_1_toy_time_input.png)

**Игрушечный мир: пять способов подать время генератору действий.** Политика с чанками действий в простом мире (точечный робот, кнопка, две лампы) должна начать движение, коснуться кнопки или отпустить её в назначенный момент. Варианты различаются только тем, что о времени получает генератор действий: разность до записи линии времени у каждого действия (`ours`), одну разность на чанк (`chunk`), число и прошедшее время порознь (`raw`), флажок внешнего таймера (`ext`) или ничего (`none`). Столбец — доля попыток в допуске.

**Оговорки.** Записи линии времени даны готовыми, события — тоже; восприятия и настоящего языка нет. Внешний таймер не знает расстояния до кнопки, поэтому «касание в момент» у него проваливается. Одно обучение на вариант; подробности — `prototype/README.md`.

**Откуда.** RESULTS.md, раздел 1; файлы: `prototype/results/ours__seen+holes_N+x2+rate_fast+rate_slow+hit_only+pausable.json`, `prototype/results/chunk__seen+holes_N+x2+rate_fast+rate_slow+hit_only+pausable.json`, `prototype/results/raw__seen+holes_N+x2+rate_fast+rate_slow+hit_only+pausable.json`, `prototype/results/ext_fire__seen+holes_N+x2+rate_fast+rate_slow+hit_only+pausable.json`, `prototype/results/none__seen+holes_N+x2+rate_fast+rate_slow+hit_only+pausable.json`.

## r01_2_toy_long_wait

![Игрушечный мир: долгое ожидание — сон по записи и насыщение кодирования](r01_2_toy_long_wait.png)

**Игрушечный мир: долгое ожидание — сон по записи и насыщение кодирования.** Политика обучена на интервалах до 60 с. Слева — ожидание 10 минут: без сна робот уползает с места, сон по предсказанной длительности просыпает момент; сон по записи линии времени (модель выбирает, до какой записи спать, момент пробуждения считает код) и насыщение (разности больше 30 с подаются как 30 с) вместе дают 100 %. Справа — тот же вариант на ожиданиях от 10 минут до недели: доля касаний в допуске и число вызовов модели на эпизод.

**Оговорки.** Записи линии времени даны готовыми (без планировщика). Число вызовов растёт примерно на три с каждым удесятерением ожидания. Без сна даже с насыщением робот уползает почти во всех эпизодах. Подробности и полный путь от инструкции (`plan_sat`) — `prototype/README.md`.

**Откуда.** RESULTS.md, раздел 1; файлы: `prototype/results/ours__wait_600+hold_600+wait_3600.json`, `prototype/results/ours_sleep__seen+wait_600+hold_600+wait_3600.json`, `prototype/results/ptr_sleep__seen+wait_600+hold_600+wait_3600.json`, `prototype/results/sat__seen+holes_N+x2+rate_fast+rate_slow2+rate_slow+hit_only+wait.json`, `prototype/results/aug_sleep__seen+wait_600+hold_600+wait_3600.json`, `prototype/results/sat_sleep__seen+wait_600+hold_600+wait_3600.json`, `prototype/results/sat_sleep__big_10min+big_1h+big_10h+big_week+big_hold_10h.json`.

## r02_1_smolvla_time_input

![SmolVLA, одна лампа: линия времени против других способов подать время](r02_1_smolvla_time_input.png)

**SmolVLA, одна лампа: линия времени против других способов подать время.** SmolVLA обучена ставить куб на диск через N секунд после загорания лампы. Варианты различаются входом времени: разность до момента цели у каждого действия чанка (`ours`), одна разность на чанк (`chunk`), флажок обученного внешнего таймера (`ext`), сырые числа (`raw`), ничего (`none`). Столбцы — доля эпизодов, где куб поставлен в пределах 0,15 с от момента, на трёх наборах задержек.

**Оговорки.** Момент лампы — подсказка симулятора, момент цели считает код; модель здесь только исполняет. Флажок таймера и сырые числа подаются через вектор состояния, разности — на вход генератора действий (пути сигнала разные). Без времени куб ставится через ~4 с при любом N. У `ours` без поправки «стоять после конца» робот двигается после конца задания во всех эпизодах (у `ours_t` — 0–1 %). На задаче с переменной высотой (`ours_v`, `ext_v`, `bound_fixed_lead`) картинки нет.

**Откуда.** RESULTS.md, раздел 2; файлы: `vla/results/ours_step_010000__seen__awake.json`, `vla/results/chunk_step_010000__seen__awake.json`, `vla/results/ext_step_010000__seen__awake.json`, `vla/results/raw_step_010000__seen__awake.json`, `vla/results/none_step_010000__seen__awake.json`, `vla/results/ours_step_010000__holes__awake.json`, `vla/results/chunk_step_010000__holes__awake.json`, `vla/results/ext_step_010000__holes__awake.json`, `vla/results/raw_step_010000__holes__awake.json`, `vla/results/none_step_010000__holes__awake.json`, `vla/results/ours_step_010000__x2__awake.json`, `vla/results/chunk_step_010000__x2__awake.json`, `vla/results/ext_step_010000__x2__awake.json`, `vla/results/raw_step_010000__x2__awake.json`, `vla/results/none_step_010000__x2__awake.json`.

## r02_2_smolvla_sleep

![SmolVLA, одна лампа: ожидание со сном и без](r02_2_smolvla_sleep.png)

**SmolVLA, одна лампа: ожидание со сном и без.** Та же модель `ours`. Без сна исполнитель вызывает модель на каждом чанке (каждые 0,5 с); со сном — спит до записи на линии времени и просыпается заранее. Длина столбца — среднее число вызовов модели на эпизод, у подписи — сколько эпизодов выполнено в момент. Со сном число вызовов не зависит от длины ожидания (около 17), точность не падает.

**Оговорки.** Правило сна простое и задано кодом исполнителя; на задаче с переменной высотой один сбой на 96 эпизодов. Момент лампы — подсказка симулятора. Наборы небольшие (16–48 эпизодов на долгих ожиданиях).

**Откуда.** RESULTS.md, раздел 2; файлы: `vla/results/ours_step_010000__seen__awake.json`, `vla/results/ours_step_010000__seen__sleep.json`, `vla/results/ours_step_010000__x2__awake.json`, `vla/results/ours_step_010000__x2__sleep.json`, `vla/results/ours_step_010000__w600__awake.json`, `vla/results/ours_step_010000__w600__sleep.json`, `vla/results/ours_step_010000__w3600__sleep.json`, `vla/results/ours_step_010000__w36000__sleep.json`.

## r03_1_two_lamps_self

![SmolVLA, две лампы: модель сама строит линию времени](r03_1_two_lamps_self.png)

**SmolVLA, две лампы: модель сама строит линию времени.** Две лампы загораются в случайные моменты, отсчёт — от названной лампы или от «сейчас». В режиме «сама» момент события записывает наблюдатель по кадрам камеры, якорь выбирает планировщик по тексту; в режиме oracle то и другое даёт симулятор. Синие столбцы — доля эпизодов, где куб поставлен в момент; оранжевые — доля эпизодов, где схват ушёл больше чем на 5 см до события.

**Оговорки.** В каждой инструкции одно число, и его значение читает код регулярным выражением: указатель числа не проверен. Якорь двоичный («сейчас» или названная лампа), единица одна — секунды. Отложенные шаблоны — новые сочетания виденных фраз. Фальстарты без сна 8–15 % есть и с подсказкой симулятора; их причина разобрана в разделах 6 и 7. Контрольных вариантов на этой задаче нет.

**Откуда.** RESULTS.md, раздел 3; файлы: `vla/results/plan_step_010000__dseen__awake_oracle.json`, `vla/results/plan_step_010000__dseen__awake_self.json`, `vla/results/plan_step_010000__dseen__awake_self_w2.json`, `vla/results/plan_step_010000__dheld__awake_self_w2.json`, `vla/results/plan_step_010000__dholes__awake_self_w2.json`, `vla/results/plan_step_010000__dnovel__awake_self_w2.json`, `vla/results/plan_step_010000__dnovel2__awake_self_w2.json`, `vla/results/plan_step_010000__dx2__awake_self_w2.json`, `vla/results/plan_step_010000__dseen__sleep_self.json`, `vla/results/plan_step_010000__dw600__sleep_self.json`.

## r04_1_intent_roles

![SmolVLA, две лампы: роли намерения «положить», «схватить», «тронуться»](r04_1_intent_roles.png)

**SmolVLA, две лампы: роли намерения «положить», «схватить», «тронуться».** В инструкции сказано, что должно произойти в момент t*: куб лежит на диске, куб схвачен или робот трогается. Столбцы — доля намерений каждой роли, исполненных в пределах 0,15 с от t*. «Тронуться» засчитывается по первому сдвигу схвата на 2 см (минус 5 шагов), заданному заранее.

**Оговорки.** «Тронуться» без сна проваливается: схват уползает от исходной точки за время ожидания, хотя сам перенос начинается по расписанию (мера по моменту схвата выбрана после просмотра результатов; на картинке её нет). Провал «схватить» и «тронуться» со сном оказался ошибкой исполнителя (раздел 7, картинка r07_2). Текст инструкции виден генератору действий напрямую, и роль он берёт из текста (раздел 5, r05_1). Значение числа читает код.

**Откуда.** RESULTS.md, раздел 4; файлы: `vla/results/role_step_010000__rseen__awake_oracle.json`, `vla/results/role_step_010000__rseen__awake_self.json`, `vla/results/role_step_010000__rheld__awake_self.json`, `vla/results/role_step_010000__rnovel2__awake_self.json`, `vla/results/role_step_010000__rx2__awake_self.json`, `vla/results/role_step_010000__rseen__sleep_self.json`.

## r05_1_interventions_stage0

![Этап 0: вмешательство в линию времени](r05_1_interventions_stage0.png)

**Этап 0: вмешательство в линию времени.** Проверка, определяет ли действие запись на линии времени. В запись вносится изменение — момент намерения сдвинут на 2 с, намерение стёрто, событием записана другая лампа, роль намерения заменена, — а текст и картинки остаются прежними. Синий столбец — доля эпизодов, где робот повёл себя так, как требует изменённая запись; оранжевый — как требуют текст или прежний момент.

**Оговорки.** Момент постановки идёт за записью (сдвиг, подмена лампы), опускание куба без намерения не происходит. Но начало переноса записью-намерением не управляется (при стёртом намерении куб схвачен в 79 % эпизодов), а роль намерения модель берёт из текста. Режим oracle: событие и якорь дал симулятор. Сдвиг на 2 с равносилен другому N из обученного диапазона. Повтор проверки без вмешательства отличается на 2 эпизода из 96.

**Откуда.** RESULTS.md, раздел 5; файлы: `vla/results/plan_step_010000__dseen__awake_oracle.json`, `vla/results/plan_step_010000__dseen__awake_oracle_shift+2.json`, `vla/results/plan_step_010000__dseen__awake_oracle_shift-2.json`, `vla/results/plan_step_010000__dseen__awake_oracle_erase.json`, `vla/results/plan_step_010000__dseen__awake_oracle_swap.json`, `vla/results/role_step_010000__rseen__awake_oracle_force_place.json`, `vla/results/role_step_010000__rseen__awake_oracle_force_pick.json`, `vla/results/role_step_010000__rseen__awake_oracle_force_start.json`.

## r06_1_false_starts_by_wait

![Этап 0: доля фальстартов растёт с длительностью ожидания; со сном их нет](r06_1_false_starts_by_wait.png)

**Этап 0: доля фальстартов растёт с длительностью ожидания; со сном их нет.** Фальстарт — схват ушёл от исходной точки больше чем на 5 см до того, как загорелась названная лампа. Эпизоды разбиты по тому, через сколько секунд от начала загорелась лампа. Без сна (модель вызывается каждые 0,5 с) доля фальстартов растёт с длиной ожидания; `plan_d` — та же модель, при обучении которой в каждый пакет добавлено 5 кадров «помеха горит, названная ещё нет» с меткой «стоять». Со сном до события модель не вызывается.

**Оговорки.** Предположение, что фальстарты вызывает загоревшаяся лампа-помеха, не подтвердилось: при равном времени с начала эпизода частоты почти равны, а добавка кадров (`plan_d`) порог 2 % не достигла. Разница plan и plan_d не установлена (одно обучение, p = 0,15). У plan на тех же четырёх наборах, что у plan_d, другие знаменатели (97 / 47 / 47 / 62 эпизода).

**Откуда.** RESULTS.md, раздел 6; файлы: `vla/results/plan_step_010000__dseen__awake_self_w2.json`, `vla/results/plan_step_010000__dheld__awake_self_w2.json`, `vla/results/plan_step_010000__dholes__awake_self_w2.json`, `vla/results/plan_step_010000__dx2__awake_self_w2.json`, `vla/results/plan_step_010000__dnovel__awake_self_w2.json`, `vla/results/plan_step_010000__dnovel2__awake_self_w2.json`, `vla/results/plan_d_step_010000__dseen__awake_self_w2.json`, `vla/results/plan_d_step_010000__dheld__awake_self_w2.json`, `vla/results/plan_d_step_010000__dholes__awake_self_w2.json`, `vla/results/plan_d_step_010000__dx2__awake_self_w2.json`, `vla/results/plan_step_010000__dseen__sleep_self.json`.

## r07_1_arm_drift

![Этап 0: как движется рука, пока робот без сна ждёт события](r07_1_arm_drift.png)

**Этап 0: как движется рука, пока робот без сна ждёт события.** Уход схвата от исходной точки по шагам управления до события, по всем эпизодам с отсчётом от лампы, где событие ещё не наступило: медиана и 90-й процентиль. Рука сползает с первой секунды и во всех эпизодах; когда уход достигает около 5 см, начинается подход к кубу — это и есть фальстарт.

**Оговорки.** Прогон с журналом пути (`--trace 1`), в нём фальстартов 15 против 10 в прежнем прогоне на тех же сценах — разброс между запусками проверки. Почему «стоять» у модели смещено в сторону куба, не проверялось. Со сном позу держит исполнитель, и фальстартов нет (r06_1).

**Откуда.** RESULTS.md, раздел 7; файлы: `vla/results/plan_step_010000__dseen__awake_self_w2_trace.json`.

## r07_2_sleep_fix

![Этап 0: сон на ролях «схватить» и «тронуться» — исправление исполнителя](r07_2_sleep_fix.png)

**Этап 0: сон на ролях «схватить» и «тронуться» — исправление исполнителя.** Одна модель (`role`), три способа исполнения: без сна; со сном по прежнему правилу; со сном, где интервал проверок «сна без срока» сбрасывается, когда событие записано. Столбцы — доля намерений каждой роли, исполненных в момент. После исправления сон точнее работы без сна, в том числе на роли «тронуться», которая без сна проваливалась из-за сползания руки (r07_1).

**Оговорки.** Прогон с журналом решений (`…_sleep_self_trace`) повторяет прежний один в один. Два оставшихся промаха «тронуться» — старт на 0,35 и 1,05 с раньше срока. На весах `plan` ключ не проверялся.

**Откуда.** RESULTS.md, раздел 7; файлы: `vla/results/role_step_010000__rseen__awake_self.json`, `vla/results/role_step_010000__rseen__sleep_self.json`, `vla/results/role_step_010000__rseen__sleep_self_fresh.json`.

## r08_1_parser_heldout

![Шаг 1а: доля команд, разобранных целиком, на группах подбора и на итоговых группах](r08_1_parser_heldout.png)

**Шаг 1а: доля команд, разобранных целиком, на группах подбора и на итоговых группах.** Планировщик (2,2 млн параметров поверх замороженной языковой части SmolVLA) выделяет куски действий и событий, связывает каждую длительность с действием и событием и определяет вид намерения. Точка — один запуск обучения; мера — доля команд с незнакомыми шаблонами, разобранных целиком. Вариант f (готовые шаблоны) не прошёл порог 95 % на своей итоговой группе `test2`; вариант g (составные выражения времени) прошёл на новой итоговой группе `test3`, написанной отдельным агентом, но на её 18 новых построениях — 92–93 %.

**Оговорки.** Все команды порождены грамматикой: три действия со временем, две лампы; это не свободная речь. Группы подбора видели при разработке. Вся разница на новых построениях test3 — один шаблон, который не разбирается ни разу. Различия в 1–2 п. п. между запусками не установлены.

**Откуда.** RESULTS.md, раздел 8 и «Дополнение»; файлы: `vla/results/plan2_f0__dev.json`, `vla/results/plan2_f1__dev.json`, `vla/results/plan2_f2__dev.json`, `vla/results/plan2_f0__test.json`, `vla/results/plan2_f1__test.json`, `vla/results/plan2_f2__test.json`, `vla/results/plan2_f0__test2.json`, `vla/results/plan2_f1__test2.json`, `vla/results/plan2_f2__test2.json`, `vla/results/plan2_g0__dev.json`, `vla/results/plan2_g1__dev.json`, `vla/results/plan2_g2__dev.json`, `vla/results/plan2_g0__test.json`, `vla/results/plan2_g1__test.json`, `vla/results/plan2_g2__test.json`, `vla/results/plan2_g0__test2.json`, `vla/results/plan2_g1__test2.json`, `vla/results/plan2_g2__test2.json`, `vla/results/plan2_g0__test3.json`, `vla/results/plan2_g1__test3.json`, `vla/results/plan2_g2__test3.json`, `vla/results/plan2_g0__test3_bytpl.json`, `vla/results/plan2_g1__test3_bytpl.json`, `vla/results/plan2_g2__test3_bytpl.json`.

## r08_2_parser_binding

![Шаг 1а: привязка числа и события к действию против правила «по порядку»](r08_2_parser_binding.png)

**Шаг 1а: привязка числа и события к действию против правила «по порядку».** Доля команд, где планировщик связал каждую длительность с нужным действием и событием. Серый — контроль: числа раздаются действиям по порядку их появления в тексте. На перекрёстных командах (числа идут не в порядке действий) контроль не работает совсем, планировщик — почти всегда.

**Оговорки.** Подпись у синего столбца — главный запуск и все три запуска. Ошибки привязки на test3 (все команды) — почти целиком один шаблон, где вторая длительность привязывается к «сейчас». Грамматика шаблонная, это не свободная речь.

**Откуда.** RESULTS.md, раздел 8 и «Дополнение»; файлы: `vla/results/plan2_f0__test2.json`, `vla/results/plan2_f1__test2.json`, `vla/results/plan2_f2__test2.json`, `vla/results/plan2_g0__test3.json`, `vla/results/plan2_g1__test3.json`, `vla/results/plan2_g2__test3.json`, `vla/results/plan2_g0__test3.json`, `vla/results/plan2_g1__test3.json`, `vla/results/plan2_g2__test3.json`.

## r09_1_tl2_vs_control

![Шаг 1б: модель со списком записей против обычной SmolVLA](r09_1_tl2_vs_control.png)

**Шаг 1б: модель со списком записей против обычной SmolVLA.** Доля эпизодов, в которых каждое намерение со временем исполнено в пределах 0,15 с от своего момента, а каждое намерение без времени — исполнено. Синие столбцы — модель шага 1б (`tl2_a`): текст на входе очищен от слов о времени, момент и содержание действия задаёт запись на линии времени. Серые — контроль (`none_a`): обычная SmolVLA с полным текстом команды, обученная на тех же демонстрациях.

**Оговорки.** Контроль умеет действия (команды без времени — 48 из 48), но не умеет ждать. В наборе `mact` у контроля засчитаны только эпизоды без времени (17 из 17), со временем — ни одного. У контроля наборы `m1held` и `mact` посчитаны на 48 эпизодах, у `tl2_a` — на 96. Обучение каждой модели одно.

**Откуда.** RESULTS.md, раздел 9; файлы: `vla/results/tl2_a_step_010000__muntimed__awake_self.json`, `vla/results/tl2_a_step_010000__m1seen__awake_self.json`, `vla/results/tl2_a_step_010000__m1held__awake_self.json`, `vla/results/tl2_a_step_010000__m2held__awake_self.json`, `vla/results/tl2_a_step_010000__mc2held__awake_self.json`, `vla/results/tl2_a_step_010000__mact__awake_self.json`, `vla/results/none_a_step_010000__muntimed__awake.json`, `vla/results/none_a_step_010000__m1seen__awake.json`, `vla/results/none_a_step_010000__m1held__awake.json`, `vla/results/none_a_step_010000__m2held__awake.json`, `vla/results/none_a_step_010000__mc2held__awake.json`, `vla/results/none_a_step_010000__mact__awake.json`.

## r09_2_interventions

![Шаг 1б: вмешательство в линию времени](r09_2_interventions.png)

**Шаг 1б: вмешательство в линию времени.** Проверка того, что действие и его момент задаёт запись на линии времени, а не текст. В запись вносится изменение (содержание двух намерений переставлено; момент одной записи сдвинут на 2 с; намерения стёрты), текст команды и картинки остаются прежними. Столбец — доля эпизодов, где робот повёл себя так, как требует изменённая запись.

**Оговорки.** На этапе 0 (модель с двумя местами на линии времени) подмена роли шла за записью в 3 % эпизодов, а при стёртом намерении куб был схвачен в 79 % (RESULTS.md, раздел 5). Подмена содержания проверена на одной паре действий («нажми» и «поставь»). Обучение одно.

**Откуда.** RESULTS.md, раздел 9; файлы: `vla/results/tl2_a_step_010000__mswap__awake_self_swap.json`, `vla/results/tl2_a_step_010000__mshift__awake_self_shift0p2.json`, `vla/results/tl2_a_step_010000__mshift__awake_self_shift1m2.json`, `vla/results/tl2_a_step_010000__m1seen__awake_self_erase.json`.

## r09_3_executor_rule

![Шаг 1б: три правила «стоять» у исполнителя на одних и тех же весах](r09_3_executor_rule.png)

**Шаг 1б: три правила «стоять» у исполнителя на одних и тех же весах.** Одна модель (`tl2_a`), один набор (`m2held`, первые 48 эпизодов), три варианта того, как исполнитель держит позу, пока модель говорит «стоять». Синие столбцы — доля эпизодов, где оба намерения исполнены в свой момент; оранжевые — доля эпизодов с фальстартом.

**Оговорки.** Главная оговорка шага 1б: с прежним правилом те же веса дают 29 %. Правило отлаживалось на части этих же эпизодов.

**Откуда.** RESULTS.md, раздел 9; файлы: `vla/results/tl2_a_step_010000__m2held__awake_self_fix0.json`, `vla/results/tl2_a_step_010000__m2held__awake_self_fix1.json`, `vla/results/tl2_a_step_010000__m2held__awake_self.json`.

## r09_4_second_run

![Шаг 1б: два запуска обучения одной и той же модели](r09_4_second_run.png)

**Шаг 1б: два запуска обучения одной и той же модели.** Модель шага 1б обучена дважды на одних и тех же демонстрациях с разным зерном (`tl2_a`, `tl2_b`). Первые три группы — доля эпизодов, где каждое намерение исполнено в свой момент; следующие четыре — вмешательства в линию времени (оба действия в ожидаемый момент; при стёртых намерениях — куб не схвачен); последние две — «подними куб» со временем, которого в обучении не было (20 и 28 эпизодов набора `mlift`).

**Оговорки.** Критерии шага 1б у второго запуска выполнены на тех же или лучших цифрах. Расходится последняя группа: «подними куб к моменту» второй запуск исполняет в 13 эпизодах из 28 (первый — в 26), в 12 эпизодах нажимает на куб вместо подъёма. У второго запуска нет проверок со сном и наборов `m1held`, `mact`, `m1w600`, `m2w600`, `mc2w600`.

**Откуда.** RESULTS.md, раздел 9; файлы: `vla/results/tl2_a_step_010000__m1seen__awake_self.json`, `vla/results/tl2_a_step_010000__m2held__awake_self.json`, `vla/results/tl2_a_step_010000__mc2held__awake_self.json`, `vla/results/tl2_a_step_010000__mshift__awake_self_shift0p2.json`, `vla/results/tl2_a_step_010000__mshift__awake_self_shift1m2.json`, `vla/results/tl2_a_step_010000__mswap__awake_self_swap.json`, `vla/results/tl2_a_step_010000__m1seen__awake_self_erase.json`, `vla/results/tl2_a_step_010000__mlift__awake_self.json`, `vla/results/tl2_b_step_010000__m1seen__awake_self.json`, `vla/results/tl2_b_step_010000__m2held__awake_self.json`, `vla/results/tl2_b_step_010000__mc2held__awake_self.json`, `vla/results/tl2_b_step_010000__mshift__awake_self_shift0p2.json`, `vla/results/tl2_b_step_010000__mshift__awake_self_shift1m2.json`, `vla/results/tl2_b_step_010000__mswap__awake_self_swap.json`, `vla/results/tl2_b_step_010000__m1seen__awake_self_erase.json`, `vla/results/tl2_b_step_010000__mlift__awake_self.json`.

## r10_1_addon_vs_joint

![Шаг 1в: время как надстройка над замороженным умением](r10_1_addon_vs_joint.png)

**Шаг 1в: время как надстройка над замороженным умением.** Доля эпизодов, где каждое намерение исполнено в свой момент. Умение (`skill_a`) обучено только на командах без времени и заморожено. `time_a` — поверх него обучено только чтение линии времени (1,5 млн параметров из 451 млн). `tlora_a` — то же и малые адаптеры в генераторе действий (4,9 млн). `tl2_a` — общее обучение шага 1б (101 млн обучаемых параметров), для сравнения.

**Оговорки.** Серый столбец на «поставь» со временем — нижняя граница: умение ждать не умеет. У `skill_a` остальные наборы со временем не проверялись. Обучение каждой модели одно; наборы по 48–96 эпизодов.

**Откуда.** RESULTS.md, раздел 10; файлы: `vla/results/skill_a_step_010000__muntimed__awake_self.json`, `vla/results/skill_a_step_010000__m1seen__awake_self.json`, `vla/results/time_a_step_010000__muntimed__awake_self.json`, `vla/results/time_a_step_010000__m1seen__awake_self.json`, `vla/results/time_a_step_010000__m1tap__awake_self.json`, `vla/results/time_a_step_010000__m1pick__awake_self.json`, `vla/results/time_a_step_010000__m2held__awake_self.json`, `vla/results/time_a_step_010000__mc2held__awake_self.json`, `vla/results/tlora_a_step_010000__muntimed__awake_self.json`, `vla/results/tlora_a_step_010000__m1seen__awake_self.json`, `vla/results/tlora_a_step_010000__m1tap__awake_self.json`, `vla/results/tlora_a_step_010000__m1pick__awake_self.json`, `vla/results/tlora_a_step_010000__m2held__awake_self.json`, `vla/results/tlora_a_step_010000__mc2held__awake_self.json`, `vla/results/tl2_a_step_010000__muntimed__awake_self.json`, `vla/results/tl2_a_step_010000__m1seen__awake_self.json`, `vla/results/tl2_a_step_010000__m1tap__awake_self.json`, `vla/results/tl2_a_step_010000__m1pick__awake_self.json`, `vla/results/tl2_a_step_010000__m2held__awake_self.json`, `vla/results/tl2_a_step_010000__mc2held__awake_self.json`.

## r10_2_lift_transfer

![Шаг 1в: перенос времени на действие «подними куб»](r10_2_lift_transfer.png)

**Шаг 1в: перенос времени на действие «подними куб».** «Подними куб» в обучении встречалось только без времени. Три меры: для намерений «начать в момент» — робот тронулся в пределах 0,15 с от момента (20 эпизодов); для «выполнить к моменту» (28 эпизодов) — схват закрылся на кубе в момент (так исполняет решатель) и куб поднят на 5 см в момент (строго).

**Оговорки.** «Начать в момент» переносится у всех моделей с обученным временем. «Выполнить к моменту» у надстройки `time_a` не переносится: в 27 эпизодах из 28 робот нажимает на куб вместо подъёма. У общего обучения перенос «к моменту» зависит от запуска: 26 из 28 у `tl2_a` и 13 из 28 у `tl2_b` (в 12 эпизодах — нажатие вместо подъёма). По строгой мере ноль у всех, включая решатель. 20 и 28 эпизодов.

**Откуда.** RESULTS.md, раздел 10; файлы: `vla/results/skill_a_step_010000__mlift__awake_self.json`, `vla/results/time_a_step_010000__mlift__awake_self.json`, `vla/results/tlora_a_step_010000__mlift__awake_self.json`, `vla/results/tl2_a_step_010000__mlift__awake_self.json`, `vla/results/tl2_b_step_010000__mlift__awake_self.json`.

## r10_3_begin_minus_duration

![Шаг 1в: «выполнить к моменту» — выученное поведение против «начать за длительность действия»](r10_3_begin_minus_duration.png)

**Шаг 1в: «выполнить к моменту» — выученное поведение против «начать за длительность действия».** Одна модель (`time_a`), намерения «выполнить к моменту t». Светлые столбцы — модель получает запись «выполнить к t» и ведёт себя, как выучила по демонстрациям со временем. Тёмные — исполнитель подаёт ту же запись как «начать в t − D», где D — медианная длительность этого действия в исполнениях той же моделью команд без времени (набор `muntimed`): 20 шагов для «нажми», 22 для «схвати», 55 для «поставь», 31 для «подними». Слева допуск 0,15 с, справа 0,05 с.

**Оговорки.** Приём общий (работает на действии без примеров со временем), но грубее выученного: в 0,05 с попадает меньше намерений. D — константа, которую считает код по событиям симулятора; на этой сцене длительности действий почти не зависят от положения куба. 23–50 намерений на строку, одно обучение.

**Откуда.** RESULTS.md, раздел 10; файлы: `vla/results/time_a_step_010000__m1tap__awake_self.json`, `vla/results/time_a_step_010000__m1tap__awake_self_lead20.json`, `vla/results/time_a_step_010000__m1pick__awake_self.json`, `vla/results/time_a_step_010000__m1pick__awake_self_lead22.json`, `vla/results/time_a_step_010000__m1seen__awake_self.json`, `vla/results/time_a_step_010000__m1seen__awake_self_lead55.json`, `vla/results/time_a_step_010000__mlift__awake_self.json`, `vla/results/time_a_step_010000__mlift__awake_self_lead31.json`, `vla/results/time_a_step_010000__muntimed__awake_self.json`.

## r10_4_training_loss

![Шаг 1в: потеря при обучении трёх моделей на одних и тех же демонстрациях](r10_4_training_loss.png)

**Шаг 1в: потеря при обучении трёх моделей на одних и тех же демонстрациях.** Потеря (среднее за 100 шагов) по журналам обучения. `tl2_a` — общее обучение генератора действий; `time_a` — поверх замороженного умения обучается только чтение линии времени; `tlora_a` — оно же и адаптеры. Демонстрации одни и те же (`raw_mtrain`, 1575 эпизодов).

**Оговорки.** Потеря на обучении, не на проверке. Показывает, насколько каждая модель способна подогнать поведение со временем: одно чтение линии времени останавливается заметно выше.

**Откуда.** RESULTS.md, раздел 10; файлы: `vla/logs/train_tl2_a.log`, `vla/logs/train_time_a.log`, `vla/logs/train_tlora_a.log`.

## r10_5_heldout_tap

![Шаг 1в: надстройка без примеров «нажми» со временем](r10_5_heldout_tap.png)

**Шаг 1в: надстройка без примеров «нажми» со временем.** Четыре надстройки поверх одного замороженного умения (`skill_a`): у `time_a` и `time_h` обучается только чтение линии времени, у `tlora_a` и `tlora_h` — оно же и малые адаптеры в генераторе действий. У `time_a` и `tlora_a` в обучении были эпизоды, где у «нажми» есть время; у `time_h` и `tlora_h` их нет (`--no_timed tap`): «нажми» со временем для них отложенное действие. В первых четырёх группах — доля эпизодов, где все намерения исполнены в свой момент (±0,15 с); в последней — доля эпизодов «подними куб, начать в момент», где куб вообще поднят.

**Оговорки.** «Подними куб» со временем не было в обучении ни у одной из четырёх моделей. В последней группе 20 эпизодов набора `mlift`, в остальных — 48 или 96. У `time_h` и `tlora_h` в обучении 952 эпизода вместо 1575: из набора убраны все эпизоды с «нажми» со временем. С адаптерами отложенное «нажми» со временем чаще доводится до касания (29 эпизодов из 48 против 0), но не в свой момент: рука уходит к кубу заранее. Обучение каждой модели одно.

**Откуда.** RESULTS.md, раздел 10; файлы: `vla/results/time_a_step_010000__muntimed__awake_self.json`, `vla/results/time_a_step_010000__m1seen__awake_self.json`, `vla/results/time_a_step_010000__m1pick__awake_self.json`, `vla/results/time_a_step_010000__m1tap__awake_self.json`, `vla/results/time_a_step_010000__mlift__awake_self.json`, `vla/results/time_h_step_010000__muntimed__awake_self.json`, `vla/results/time_h_step_010000__m1seen__awake_self.json`, `vla/results/time_h_step_010000__m1pick__awake_self.json`, `vla/results/time_h_step_010000__m1tap__awake_self.json`, `vla/results/time_h_step_010000__mlift__awake_self.json`, `vla/results/tlora_a_step_010000__muntimed__awake_self.json`, `vla/results/tlora_a_step_010000__m1seen__awake_self.json`, `vla/results/tlora_a_step_010000__m1pick__awake_self.json`, `vla/results/tlora_a_step_010000__m1tap__awake_self.json`, `vla/results/tlora_a_step_010000__mlift__awake_self.json`, `vla/results/tlora_h_step_010000__muntimed__awake_self.json`, `vla/results/tlora_h_step_010000__m1seen__awake_self.json`, `vla/results/tlora_h_step_010000__m1pick__awake_self.json`, `vla/results/tlora_h_step_010000__m1tap__awake_self.json`, `vla/results/tlora_h_step_010000__mlift__awake_self.json`.

## r10_6_addon_second_run

![Шаг 1в: два запуска обучения надстройки с адаптерами](r10_6_addon_second_run.png)

**Шаг 1в: два запуска обучения надстройки с адаптерами.** Надстройка с адаптерами (чтение линии времени и LoRA ранга 16 поверх замороженного умения `skill_a`) обучена дважды с разным зерном (`tlora_a`, `tlora_b`). Первые пять групп — доля эпизодов, где каждое намерение исполнено в свой момент; следующие две — вмешательства в линию времени (оба действия в ожидаемый момент; при стёртых намерениях — куб не схвачен); последние две — «подними куб» со временем, которого в обучении не было (20 и 28 эпизодов набора `mlift`).

**Оговорки.** На наборах с примерами со временем второй запуск повторяет первый в пределах двух эпизодов; вывод «чтения линии времени и адаптеров хватает, чтобы доучить время поверх замороженного умения» держится на двух обучениях. «Подними куб к моменту» как «схват в момент» — 24 и 20 эпизодов из 28. Проверок со сном у надстроек нет. Второго запуска надстроек без «нажми» со временем (`time_h`, `tlora_h`) и надстройки без адаптеров (`time_a`) нет.

**Откуда.** RESULTS.md, раздел 10; файлы: `vla/results/tlora_a_step_010000__m1seen__awake_self.json`, `vla/results/tlora_a_step_010000__m1tap__awake_self.json`, `vla/results/tlora_a_step_010000__m1pick__awake_self.json`, `vla/results/tlora_a_step_010000__m2held__awake_self.json`, `vla/results/tlora_a_step_010000__mc2held__awake_self.json`, `vla/results/tlora_a_step_010000__mswap__awake_self_swap.json`, `vla/results/tlora_a_step_010000__m1seen__awake_self_erase.json`, `vla/results/tlora_a_step_010000__mlift__awake_self.json`, `vla/results/tlora_b_step_010000__m1seen__awake_self.json`, `vla/results/tlora_b_step_010000__m1tap__awake_self.json`, `vla/results/tlora_b_step_010000__m1pick__awake_self.json`, `vla/results/tlora_b_step_010000__m2held__awake_self.json`, `vla/results/tlora_b_step_010000__mc2held__awake_self.json`, `vla/results/tlora_b_step_010000__mswap__awake_self_swap.json`, `vla/results/tlora_b_step_010000__m1seen__awake_self_erase.json`, `vla/results/tlora_b_step_010000__mlift__awake_self.json`.

## r11_1_parse_hold_repeat

![Шаг 2а: разбор команд с удержанием и повтором](r11_1_parse_hold_repeat.png)

**Шаг 2а: разбор команд с удержанием и повтором.** Доля команд с незнакомыми шаблонами, разобранных планировщиком: целиком (действие, вид, якорь, число начала, конец удержания, период с пределом, очищенный текст — всё верно); «числа привязаны к ролям» — каждая длительность отнесена к своей роли и действию, событие — к своей лампе; «текст действия дословно» — кусок фразы с действием вырезан точно. Фиолетовый — первый заход на группе `test4`, голубой — после доводки грамматики на ней же (группа подбора), синий — итоговая группа `test5`. Серый — контроль: роли раздаются по порядку чисел в тексте.

**Оговорки.** Критерий (95 % команд целиком на итоговой группе) не выполнен: 83,9 % и 83,0 %. Роли чисел при этом назначаются верно (привязка 97,4 % и 95,3 %, конец удержания и период — 100 %), ошибки — в границах текста действия («be so kind as to raise…» — в действие попадает «to»). Команды порождены грамматикой, это не свободная речь.

**Откуда.** RESULTS.md, раздел 11; файлы: `vla/results/plan3_aens__test4.json`, `vla/results/plan3_cens__test4.json`, `vla/results/plan3_cens__test5.json`.

## r11_2_hold_repeat_robot

![Шаг 2а: удержание и повтор на роботе](r11_2_hold_repeat_robot.png)

**Шаг 2а: удержание и повтор на роботе.** Доля эпизодов, в которых каждое намерение исполнено в пределах 0,15 с от своего момента: начало действия, конец удержания (длительность состояния от своего события), каждое нажатие повтора (и нажатий ровно столько, сколько сказано). Синий — `tl3_a` (запись «закончить к моменту» появляется на линии времени после своего события), зелёный — `tl3_b` (у действия с удержанием запись «держать» стоит с самого начала), серый — контроль `none_b`: обычная SmolVLA с полным текстом на тех же демонстрациях.

**Оговорки.** Режим `self`: ошибки разбора команды входят в цифру. У `tl3_a` планировщик `plan3_c`, у `tl3_b` — `plan3_d` (та же грамматика, плюс выход «держать»). Момент своего касания, схвата и подъёма куба модель получает от симулятора. Цепочку повтора (следующее намерение после касания, счёт нажатий, остановка) и запись «закончить» после своего события ставит код исполнителя; модель исполняет ближайшее намерение (контроль — картинка `r11_7`). Каждая модель обучена один раз; разница в 1–2 эпизода не установлена.

**Откуда.** RESULTS.md, раздел 11; файлы: `vla/results/tl3_a_step_012500__mholdt5__awake_self.json`, `vla/results/tl3_a_step_012500__mrept5__awake_self.json`, `vla/results/tl3_a_step_012500__m3seen__awake_self.json`, `vla/results/tl3_a_step_012500__mlift__awake_self.json`, `vla/results/tl3_a_step_012500__m1seen__awake_self.json`, `vla/results/tl3_a_step_012500__m2held__awake_self.json`, `vla/results/tl3_a_step_012500__mc2held__awake_self.json`, `vla/results/tl3_b_step_012500__mholdt5__awake_self.json`, `vla/results/tl3_b_step_012500__mrept5__awake_self.json`, `vla/results/tl3_b_step_012500__m3seen__awake_self.json`, `vla/results/tl3_b_step_012500__mlift__awake_self.json`, `vla/results/tl3_b_step_012500__m1seen__awake_self.json`, `vla/results/tl3_b_step_012500__m2held__awake_self.json`, `vla/results/tl3_b_step_012500__mc2held__awake_self.json`, `vla/results/none_b_step_012500__mholdt5__awake.json`, `vla/results/none_b_step_012500__mrept5__awake.json`, `vla/results/none_b_step_012500__m3seen__awake.json`, `vla/results/none_b_step_012500__mlift__awake.json`.

## r11_3_hold_repeat_precision

![Шаг 2а: точность конца удержания и нажатий повтора](r11_3_hold_repeat_precision.png)

**Шаг 2а: точность конца удержания и нажатий повтора.** Доля записей, исполненных в пределах 0,15 с и в пределах одного шага (0,05 с), у модели `tl3_a` на незнакомых шаблонах. Удержание: длительность состояния (куб поднят; схват касается куба) минус заданная. Повтор: момент i-го нажатия относительно t₁ + (i − 1)·P, где t₁ — первое своё касание.

**Оговорки.** Ошибка повтора не копится от нажатия к нажатию по устройству: каждое намерение цепочки код исполнителя отсчитывает от первого касания, а не от предыдущего; измерено лишь, что исполнение этого не портит. Записи, которых робот не исполнил вовсе, считаются промахом. Обучение одно.

**Откуда.** RESULTS.md, раздел 11; файлы: `vla/results/tl3_a_step_012500__mholdt5__awake_self.json`, `vla/results/tl3_a_step_012500__mrept5__awake_self.json`.

## r11_4_hold_wording

![Шаг 2а: удержание при незнакомой формулировке действия](r11_4_hold_wording.png)

**Шаг 2а: удержание при незнакомой формулировке действия.** Доля эпизодов с удержанием, в которых состояние (куб поднят; схват касается куба) кончилось в пределах 0,15 с от заданного срока, при знакомой и при незнакомой формулировке действия. Разбор команды взят из описания эпизода (режим oracle), чтобы ошибки планировщика не мешались. У `tl3_a` до своего события о том, что действие — удержание, говорит только текст; у `tl3_b` на линии времени с самого начала стоит запись «держать».

**Оговорки.** Сравниваются два обучения с одним зерном и на одних демонстрациях; обучение каждой модели одно.

**Откуда.** RESULTS.md, раздел 11; файлы: `vla/results/tl3_a_step_012500__mholdt5__awake_oracle.json`, `vla/results/tl3_a_step_012500__mholdh5__awake_oracle.json`, `vla/results/tl3_a_step_012500__mholdt5__awake_oracle.json`, `vla/results/tl3_a_step_012500__mholdh5__awake_oracle.json`, `vla/results/tl3_b_step_012500__mholdt5__awake_oracle.json`, `vla/results/tl3_b_step_012500__mholdh5__awake_oracle.json`, `vla/results/tl3_b_step_012500__mholdt5__awake_oracle.json`, `vla/results/tl3_b_step_012500__mholdh5__awake_oracle.json`.

## r11_5_hold_interventions

![Шаг 2а: вмешательство в запись «закончить к моменту»](r11_5_hold_interventions.png)

**Шаг 2а: вмешательство в запись «закончить к моменту».** Те же 96 эпизодов набора `mhold`, запись о конце удержания на линии времени изменена, текст команды прежний. Сдвиг на +2 с и на −1 с: доля эпизодов, где состояние кончилось в пределах 0,15 с от сдвинутого момента. Стёртая запись: доля эпизодов, где состояние не кончилось в течение 5 с после прежнего срока (у `tl3_b` на месте стёртой записи остаётся запись «держать»).

**Оговорки.** Начало действия вмешательством не затронуто: запись «закончить» появляется после своего события. Обучение каждой модели одно.

**Откуда.** RESULTS.md, раздел 11; файлы: `vla/results/tl3_a_step_012500__mhold__awake_self.json`, `vla/results/tl3_a_step_012500__mhold__awake_self_shift1p2.json`, `vla/results/tl3_a_step_012500__mhold__awake_self_shift1m1.json`, `vla/results/tl3_a_step_012500__mhold__awake_self_erase1.json`, `vla/results/tl3_b_step_012500__mhold__awake_self.json`, `vla/results/tl3_b_step_012500__mhold__awake_self_shift1p2.json`, `vla/results/tl3_b_step_012500__mhold__awake_self_shift1m1.json`, `vla/results/tl3_b_step_012500__mhold__awake_self_erase1.json`.

## r11_6_hold_repeat_scale

![Шаг 2а: масштаб удержания и повтора](r11_6_hold_repeat_scale.png)

**Шаг 2а: масштаб удержания и повтора.** Доля эпизодов, где каждое намерение исполнено в свой момент, при исполнении со сном: на тех же длинах, что в обучении, и на длинах в 20 раз больше (удержание около 10 минут, период около 2 минут; по 24 эпизода). В подписи на конце столбца — среднее число вызовов модели за эпизод.

**Оговорки.** Во сне робот повторяет зафиксированную позу, модель не вызывается; линия времени будит его перед ближайшим намерением. Длины вне обучения проверены только со сном. Перенос по длине следует из устройства (моменты считает код, кодирование времени насыщается, во сне позу держит исполнитель), а не из обучения. Обучение каждой модели одно.

**Откуда.** RESULTS.md, раздел 11; файлы: `vla/results/tl3_a_step_012500__mholdt5__sleep_self.json`, `vla/results/tl3_a_step_012500__mrept5__sleep_self.json`, `vla/results/tl3_a_step_012500__mholdw5__sleep_self.json`, `vla/results/tl3_a_step_012500__mrepw5__sleep_self.json`, `vla/results/tl3_b_step_012500__mholdt5__sleep_self.json`, `vla/results/tl3_b_step_012500__mholdw5__sleep_self.json`, `vla/results/tl3_b_step_012500__mrepw5__sleep_self.json`.

## r11_7_repeat_model_vs_code

![Шаг 2а: повтор — модель и код исполнителя](r11_7_repeat_model_vs_code.png)

**Шаг 2а: повтор — модель и код исполнителя.** Контроль к категории 3. Цепочку повтора (поставить следующее намерение после касания, сосчитать нажатия, остановиться) ведёт код исполнителя `eval3.py`. Оранжевый — модель этапа 1 `tl2_a`, в обучении которой повтора не было, с тем же кодом и планировщиком; синий — `tl3_a`. Верхние три группы — первое нажатие (обычное намерение категории 1), нижние три — повторные нажатия цепочки.

**Оговорки.** Первое нажатие обе модели исполняют одинаково. Повторные нажатия модель этапа 1 исполняет в момент в 44–50 % случаев (часто на 2–3 с раньше срока или не исполняет): кода с цепочкой поверх модели категории 1 недостаточно, исполнение повтора выучено. Ведение цепочки при этом остаётся в коде, а не в модели — категория 3 в таком виде закрытой не считается. Каждая модель обучена один раз; разница в 1–2 эпизода не установлена.

**Откуда.** RESULTS.md, раздел 11, «Проверка после сессии»; файлы: `vla/results/tl2_a_step_010000__mrep__awake_self.json`, `vla/results/tl2_a_step_010000__mreplamp__awake_self.json`, `vla/results/tl2_a_step_010000__mrept5__awake_self.json`, `vla/results/tl3_a_step_012500__mrep__awake_self.json`, `vla/results/tl3_a_step_012500__mreplamp__awake_self.json`, `vla/results/tl3_a_step_012500__mrept5__awake_self.json`.

## s01_scene

![Сцена, в которой работает робот, и что видит модель](s01_scene.png)

**Сцена, в которой работает робот, и что видит модель.** Слева — вид со стороны: рука Franka Panda, синий куб на зелёном диске, красный диск, зелёная и жёлтая лампы. Лампы загораются в случайные моменты; команда называет одну из них («через 6,5 секунды после зелёной лампы»), вторая — помеха. Справа — два изображения 128×128, которые получает модель: камера над столом и камера на руке. Вида со стороны у модели нет.

**Оговорки.** Кадр из эпизода модели `tl2_a` (набор `m1seen`, эпизод 4) за секунду до загорания зелёной лампы.

**Откуда.** RESULTS.md, разделы 3 и 9; файлы: `figures/shots/tl2_a_place_by_moment/ (снимки и meta.json)`.

## s02_actions

![Действия робота по командам без времени](s02_actions.png)

**Действия робота по командам без времени.** Три действия из четырёх, по которым собраны демонстрации: «поставь куб на красный диск», «нажми на куб» (закрытый схват касается верхней грани) и «подними куб». Четвёртое — «схвати куб и поставь» — выглядит как первое. Кадры — вид со стороны в ключевые моменты; над кадром — время от прихода команды.

**Оговорки.** Исполняет скриптовый решатель, а не модель: это образцы, по которым модель учится. В командах со временем те же действия привязаны к моменту.

**Откуда.** RESULTS.md, разделы 9 и 10; файлы: `figures/shots/solver_place/ (снимки и meta.json)`, `figures/shots/solver_tap/ (снимки и meta.json)`, `figures/shots/solver_lift/ (снимки и meta.json)`.

## s03_place_by_moment

![Шаг 1б: модель ставит куб в назначенный момент](s03_place_by_moment.png)

**Шаг 1б: модель ставит куб в назначенный момент.** Один эпизод модели `tl2_a` от текста до действия. Команда называет зелёную лампу и длительность. Робот стоит, пока лампа не загорится и пока до момента далеко; за пять секунд до момента берёт куб, ждёт с ним над красным диском и опускает так, чтобы куб оказался на диске в назначенный момент. Над кадром — время относительно лампы и момента.

**Оговорки.** Один эпизод, выбран как типичный удачный (на наборе `m1seen` в момент исполнено 94 из 96). Кадры получены повтором записанных команд модели в симуляторе.

**Откуда.** RESULTS.md, раздел 9; файлы: `figures/shots/tl2_a_place_by_moment/ (снимки и meta.json)`, `vla/results/tl2_a_step_010000__m1seen__awake_self_smoke_trace.json`.

## s04_lift_three_models

![Шаг 1в: три модели исполняют «подними куб» к назначенному моменту](s04_lift_three_models.png)

**Шаг 1в: три модели исполняют «подними куб» к назначенному моменту.** Команда «подними куб через 6,8 с после жёлтой лампы»; в обучении «подними куб» было только без времени. Строки — три модели на одном и том же эпизоде, столбцы — одни и те же моменты относительно назначенного. `time_a` (обучено только чтение линии времени) подводит закрытый схват и нажимает на куб; `tlora_a` (с адаптерами) и `tl2_a` (общее обучение) хватают куб в момент и поднимают его.

**Оговорки.** Один эпизод из 28; у `time_a` так же заканчиваются 27 из 28. Короткая проверка с записью команд — отдельный прогон, исход в нём может отличаться от основного на шаг-два.

**Откуда.** RESULTS.md, раздел 10; файлы: `figures/shots/time_a_lift_by_moment/ (снимки и meta.json)`, `figures/shots/tlora_a_lift_by_moment/ (снимки и meta.json)`, `figures/shots/tl2_a_lift_by_moment/ (снимки и meta.json)`, `vla/results/time_a_step_010000__mlift__awake_self_smoke_trace.json`, `vla/results/tlora_a_step_010000__mlift__awake_self_smoke_trace.json`, `vla/results/tl2_a_step_010000__mlift__awake_self_smoke_trace.json`.

## s05_two_intents

![Шаг 1б: одна команда с двумя намерениями](s05_two_intents.png)

**Шаг 1б: одна команда с двумя намерениями.** Модель `tl2_a` исполняет команду, в которой два действия привязаны к одному событию с разными длительностями, причём в тексте они названы в обратном порядке («the latter… the former…»). Куб должен оказаться на красном диске через 6 с после зелёной лампы, касание — через 12,3 с.

**Оговорки.** Один эпизод набора `m2held` (отложенные шаблоны), выбран как удачный; на наборе оба действия в свой момент в 93 эпизодах из 96.

**Откуда.** RESULTS.md, раздел 9; файлы: `figures/shots/tl2_a_two_intents/ (снимки и meta.json)`, `vla/results/tl2_a_step_010000__m2held__awake_self_smoke_trace.json`.

## s06_heldout_tap

![Шаг 1в: «нажми» со временем у надстройки без таких примеров в обучении](s06_heldout_tap.png)

**Шаг 1в: «нажми» со временем у надстройки без таких примеров в обучении.** Команда «нажми на куб через 4,8 с после жёлтой лампы» (вид намерения — «начать в момент»). Строки — две надстройки чтения линии времени поверх одного умения на одном и том же эпизоде: `time_a` (в обучении были примеры «нажми» со временем) и `time_h` (не было). Столбцы — одни и те же шаги. `time_a` стоит до момента, затем опускает закрытый схват и касается куба. `time_h` трогается заранее, подводит закрытый схват к кубу сверху (по горизонтали в 1 см от центра куба) и останавливается выше него; куб не тронут до конца эпизода.

**Оговорки.** Один эпизод (`m1tap`, эпизод 0). Так же ведёт себя `time_h` в эпизоде «выполнить к моменту» (`figures/shots/time_h_tap_by`, эпизод 5): закрытый схват зависает над кубом, касания нет. На всём наборе `m1tap` у `time_h` касания нет в 48 эпизодах из 48. Короткая проверка с записью команд — отдельный прогон; «рука пошла» — шаг начала движения по записи проверки.

**Откуда.** RESULTS.md, раздел 10; файлы: `figures/shots/time_a_tap_begin/ (снимки и meta.json)`, `figures/shots/time_h_tap_begin/ (снимки и meta.json)`, `vla/results/time_a_step_010000__m1tap__awake_self_smoke_trace.json`, `vla/results/time_h_step_010000__m1tap__awake_self_smoke_trace.json`.

## s07_hold_lift

![Шаг 2а: модель держит куб поднятым заданное время](s07_hold_lift.png)

**Шаг 2а: модель держит куб поднятым заданное время.** Один эпизод модели `tl3_a` от текста до действия, шаблон команды из итоговой группы `test5`. Робот берёт куб и поднимает его; в момент, когда куб поднят на 5 см, на линии времени появляется запись «закончить к моменту» — через 4 с после этого события. Робот держит куб и опускает его так, чтобы куб опустился к этому моменту. Над кадром — время относительно подъёма.

**Оговорки.** Один эпизод, выбран как типичный удачный (на наборе `mholdt5` конец удержания «подними и держи» в момент в 31 эпизоде из 32). Лампы в этом эпизоде в команде не названы и на исполнение не влияют. Кадры получены повтором записанных команд модели в симуляторе.

**Откуда.** RESULTS.md, раздел 11; файлы: `figures/shots/tl3_a_hold_lift/ (снимки и meta.json)`, `vla/results/tl3_a_step_012500__mholdt5__awake_self_smoke_trace_s22.json`.

## s08_hold_press

![Шаг 2а: модель держит куб нажатым заданное время](s08_hold_press.png)

**Шаг 2а: модель держит куб нажатым заданное время.** Один эпизод модели `tl3_a` от текста до действия, шаблон команды из итоговой группы `test5`. Робот закрытым схватом нажимает на куб сверху; в момент касания на линии времени появляется запись «закончить к моменту» — через 4,2 с после касания. Робот держит куб нажатым и поднимает схват, когда срок вышел. Над кадром — время относительно касания.

**Оговорки.** Один эпизод. Конец нажатия здесь на 0,15 с позже срока — типичная величина: медиана по набору `mholdt5` +0,15 с, в пределах 0,15 с — 44 эпизода из 51. После подъёма схват в этом эпизоде ещё дважды коротко коснулся куба; мера этого не учитывает. Кадры получены повтором записанных команд модели.

**Откуда.** RESULTS.md, раздел 11; файлы: `figures/shots/tl3_a_hold_press/ (снимки и meta.json)`, `vla/results/tl3_a_step_012500__mholdt5__awake_self_smoke_trace_s16.json`.

## s09_repeat

![Шаг 2а: модель нажимает на куб с заданным периодом](s09_repeat.png)

**Шаг 2а: модель нажимает на куб с заданным периодом.** Один эпизод модели `tl3_a` от текста до действия, шаблон команды из итоговой группы `test5`. Первое нажатие — в момент, названный в команде; второе и третье — через период и два периода после первого своего касания. Над кадром — время относительно первого нажатия.

**Оговорки.** Один эпизод, выбран как типичный удачный (на наборе `mrept5` — 92 эпизода из 96). Число нажатий и моменты цепочки считает код исполнителя; модель исполняет ближайшее намерение. Кадры получены повтором записанных команд модели.

**Откуда.** RESULTS.md, раздел 11; файлы: `figures/shots/tl3_a_repeat/ (снимки и meta.json)`, `vla/results/tl3_a_step_012500__mrept5__awake_self_smoke_trace_s62.json`.

## s10_hold_press_unseen_wording

![Шаг 2а: срыв удержания при незнакомой формулировке действия](s10_hold_press_unseen_wording.png)

**Шаг 2а: срыв удержания при незнакомой формулировке действия.** Один эпизод модели `tl3_b`, формулировка действия из итоговой группы `test5` («maintain pressure on the top of the blue cube»), разбор команды от симулятора. Робот касается куба и через 0,3 с поднимает схват, как при обычном «нажми»; к сроку, когда удержание должно кончиться, нажимает ещё раз. Над кадром — время относительно первого касания.

**Оговорки.** Так исполняются все 14 эпизодов набора `mholdh5` с этой формулировкой у обеих моделей (`tl3_a` и `tl3_b`): ни одного удержания. Запись «держать» на линии времени у `tl3_b` этого не исправила. Кадры получены повтором записанных команд модели.

**Откуда.** RESULTS.md, раздел 11; файлы: `figures/shots/tl3_b_hold_press_unseen/ (снимки и meta.json)`, `vla/results/tl3_b_step_012500__mholdh5__awake_oracle_smoke_trace_s44.json`.
