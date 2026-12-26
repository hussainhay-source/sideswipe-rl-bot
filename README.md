# Sideswipe RL Bot

A bot that learns to play **Rocket League Sideswipe** 1v1 by reinforcement learning
(PPO self-play) in a fast 2D simulator, and can then play the real game **offline**
in BlueStacks by looking at the screen.

**[العربية بالأسفل](#بالعربي)**

> **Offline matches only.** Use it in Exhibition against the game's own bots.
> Do not use it online against other people.

## What you need

- Windows 10/11 (64-bit), [Python 3.11](https://www.python.org/downloads/release/python-3119/)
- An NVIDIA GPU (used for training and for reading the screen)
- To play the real game: [BlueStacks 5](https://www.bluestacks.com/) with Sideswipe installed

## Start

1. Download this repository (**Code -> Download ZIP**) and unpack it.
2. Double-click `setup.bat` (a download of several GB, once).
3. Pick one:

| File | What it does |
|---|---|
| `run_tests.bat` | checks that everything works |
| `launcher.bat` | the window that plays the real game in BlueStacks |
| `train.bat` | keeps training from the newest model |

### Playing (launcher)

1. Open Sideswipe in BlueStacks and start an **offline Exhibition** match on **S.C. Field**.
2. Run `launcher.bat` and choose which side your goal is on.
3. Use **TEST RUN (NO KEYS)** first: it shows what the bot would press and sends nothing.
4. When the panel looks right, start the live run. Keys are only sent while BlueStacks is in front.
   **STOP BOT** stops it at once.

The screen calibration in `live/approved_runtime_values.json` was measured on one PC
(a 974x548 game view). With a different window size the launcher may refuse to run until you calibrate again.

### Training

`train.bat` starts a new run from `models/v10h_iter_000996.npz`. Extra options can be added:

```bat
train.bat --iterations 500 --workers 4
```

Continue a run you stopped (from `goal-scoring-brain`):

```bat
..\.venv\Scripts\python.exe -u scripts\train_league_fast.py --i-understand-this-starts-training --resume training_runs\YOUR_RUN --workers 8
```

Rewards, drills and league settings are all in `training/configs/v10h.json`.

## Folders

| Folder | Contents |
|---|---|
| `goal-scoring-brain/envs`, `mechanics`, `vendor` | the match simulator and its physics |
| `goal-scoring-brain/training`, `rewards`, `scripts` | PPO, opponents league, rewards, start scripts |
| `goal-scoring-brain/fast` | C++ physics and observations + GPU update (prebuilt for Python 3.11) |
| `goal-scoring-brain/evaluation` | matches, drills and strength tests |
| `goal-scoring-brain/live` | launcher and everything that plays the real game |
| `goal-scoring-brain/models` | trained models |
| `bluestacks-connection` | screen capture and key presses |
| `vision` | the screen detector (YOLO11s) and tracker |

### Models

| Model | Notes |
|---|---|
| `v10g_iter_000576` | the one the launcher plays with |
| `v10h_iter_000996` | the newest, the start point of `train.bat` |
| `v9n/*`, `v6_*` | older bots, used as training and test opponents |
| `cycle4_v2`, `v1_*` | early models, used by the tests |

Models hold the weights only, without the optimiser state.

### Rebuilding the C++ parts (optional)

Needs Visual Studio Build Tools (C++). In `goal-scoring-brain`:

```bat
cd fast && ..\..\.venv\Scripts\python.exe setup_fast.py build_ext --inplace
cd gsbsim && ..\..\..\.venv\Scripts\python.exe setup_sim.py build_ext --inplace
```

## Licence

This project's own code is under the [MIT licence](LICENSE). Third-party parts,
including the vision model, keep their own licences: see [NOTICE.md](NOTICE.md).

---

<div dir="rtl">

## بالعربي

بوت يتعلم يلعب **Rocket League Sideswipe** واحد ضد واحد. يتدرب بمحاكي سريع، وبعدها يلعب اللعبة الحقيقية **أوفلاين** على BlueStacks عن طريق الشاشة.

> **للمباريات الأوفلاين فقط** ضد بوتات اللعبة. لا تستعمله أونلاين ضد ناس.

### شنو تحتاج

- ويندوز 10 أو 11، و Python 3.11 (نسخة 64)
- كرت شاشة NVIDIA
- حتى يلعب باللعبة: BlueStacks 5 وبيه Sideswipe

### شلون تبدي

1. نزّل المشروع من **Code ثم Download ZIP** وفك الضغط.
2. اضغط مرتين على `setup.bat` (ينزّل كم جيجا، مرة وحدة بس).
3. اختار:
   - `run_tests.bat` يتأكد كلشي شغال.
   - `launcher.bat` يشغل البوت على اللعبة.
   - `train.bat` يكمل التدريب من آخر نسخة.

### شلون تلعب

1. افتح مباراة **Exhibition أوفلاين** على ملعب **S.C. Field**.
2. شغّل `launcher.bat` واختار مرماك بيا جهة.
3. جرّب **TEST RUN (NO KEYS)** أول، لأنه ما يضغط أي زر.
4. إذا كلشي تمام شغّل اللعب الحقيقي. زر **STOP BOT** يوقفه فوراً.

معايرة الشاشة مقاسة على لابتوب واحد (حجم اللعبة 974x548). إذا حجم الشاشة عندك يختلف، ممكن تحتاج تعيد المعايرة.

### الرخصة

كود المشروع برخصة [MIT](LICENSE): تكدر تستعمله وتعدله وتنشره بشرط تبقي نص الرخصة. الأجزاء المأخوذة من غيرنا، ومنها موديل الرؤية، إلها رخصها الخاصة بملف [NOTICE.md](NOTICE.md).

</div>
