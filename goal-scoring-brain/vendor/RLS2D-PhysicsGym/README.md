# RLS2D-PhysicsGym — فيزياء Rocket League Sideswipe 1.12.5 + بيئة Gymnasium

بيئة محاكاة ثنائية الأبعاد (Gymnasium + Box2D) مبنية على **فيزياء اللعبة
الحقيقية** المستخرجة من ملفات النسخة المثبّتة `1.12.5` (versionCode `504379`)،
وليست من الذاكرة أو من Rocket League الأصلية.

A Gymnasium environment for Rocket League Sideswipe built from the physics
constants extracted out of the game's own cooked packages.

![arenas](docs/arenas.png)

---

## ما هو مضبوط بالضبط (bit-exact)

| | |
|---|---|
| محرك الفيزياء | Box2D، خطوة ثابتة **1/30 ثانية**، جاذبية **−980 سم/ث²** |
| الكرة | نصف قطر **150 سم**، ارتداد **0.7** ضد الملعب، friction 0.5، gravityScale 0.9 |
| سقوف السرعة | hard **2800**، soft **1380** سم/ث + الانزلاق |
| السيارة | مضلع **170×60 سم**، kinematic، تعليق 65 سم، 4 نقاط تماس |
| القيادة | سرعة قصوى **1450** سم/ث، منحنى قوة القيادة والفرامل كما في اللعبة |
| القفز | 400 سم/ث فوري + 2400 سم/ث² لمدة 0.25 ث (قمة ≈ 462 سم) |
| الدودج | **1850** سم/ث |
| التصادم | مصفوفة الفئات الـ14 كاملة (`2DCollisionDefs`) |

## ما هو تقديري (وموثّق)

| | لماذا | كيف تُصحّح |
|---|---|---|
| **شكل الملعب** | سلاسل التصادم مخزّنة داخل ملفات المراحل، وهي الملفات الوحيدة المشفّرة في اللعبة | الأبعاد مأخوذة من ميشات الملعب الحقيقية؛ يوجد ملعبان كاملان (`basic` و`longfield`) استبدل `arena_chains=` أو أعد البناء من صورة |
| **البوست** | منطقه في C++ الأصلي (`libUE4.so`)، غير موجود في أي أصل أو ini | `physics.json → boost` |
| **وحدة تسارع القيادة/القفز** | `MoveForceScaler` بلا وحدة | `physics.json → calibration` |

التفاصيل الكاملة مع مصدر كل رقم: [`docs/PHYSICS.md`](docs/PHYSICS.md) —
ومعايرة القيم التقديرية: [`docs/CALIBRATION.md`](docs/CALIBRATION.md).

---

## التثبيت

```powershell
git clone https://github.com/<USER>/RLS2D-PhysicsGym.git
cd RLS2D-PhysicsGym
python -m pip install -r requirements.txt
```

يتطلب Python 3.10+ (مُختبر على 3.11). الحزم: `box2d` (pybox2d 2.3.10)،
`gymnasium`، `numpy`، و`matplotlib` اختيارية للعرض المرئي.

لا يحتاج المشروع أي ملف من اللعبة — كل الثوابت موجودة في `physics.json`.

## الاستخدام السريع

```python
from sideswipe import SideswipeEnv

# LongField is the default; pass arena="basic" for the BSC field.
env = SideswipeEnv(arena="longfield", action_mode="box", frame_skip=3)
obs, info = env.reset(seed=0)

done = False
while not done:
    action = env.action_space.sample()                 # [move, roll, jump, boost]
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
```

### الملعبان

| | `basic` | `longfield` (الافتراضي) |
|---|---|---|
| نصف العرض | 2129.46 سم | 3408.00 سم |
| عمق المرمى (من الخط الجانبي إلى الجدار الخلفي) | 508.71 سم | 506.66 سم |
| الوجه الأمامي للمرمى | 1992.75 سم | 3269.25 سم |
| الجدار الخلفي | 2638.17 سم | 3914.66 سم |
| السقف | 2683.41 سم | 2683.41 سم |
| ارتفاع المرمى | 748.0 سم | 747.6 سم |

الهندسة المختارة تحكم كل شيء: سلاسل التصادم، حدود السيارة، ارتداد الكرة،
مناطق التصويب والتسجيل، تطبيع الملاحظات والمكافآت، والرسم. للتفاصيل
[`docs/PHYSICS.md`](docs/PHYSICS.md#5-arena-geometry).

### مساحة الحركة

`action_mode="box"` → `Box(-1, 1, (4,))` بترتيب:

| index | المعنى |
|---|---|
| 0 | `move` — يمين/يسار (عصا التحكم) |
| 1 | `roll` — دوران في الهواء / دريفت على الأرض |
| 2 | `jump` — يُفعّل عند تجاوز 0 (حافة صاعدة) |
| 3 | `boost` — يُفعّل عند تجاوز 0 |

أو `action_mode="dict"` بـ `{"move": Box(-1,1,(1,)), "jump": Discrete(2), "boost": Discrete(2), "roll": Box(-1,1,(1,))}`.

### الملاحظات (19 قيمة، مُطبّعة)

موقع/سرعة/زاوية السيارة، التلامس، البوست، عدد القفزات، موقع/سرعة الكرة،
والفروق النسبية بين الكرة والسيارة.

### المكافأة

`+10` هدف، `−10` هدف في مرماك، بالإضافة إلى shaping محتمل يقود الكرة نحو مرمى
الخصم (`shaping_scale`، افتراضي 3.0).

---

## التشغيل والتدريب

```powershell
# بوت هيوريستي مرفق (baseline) — يسجّل 10/10 في Free Play
python train/play.py --scripted --render human    # نافذة matplotlib
python train/play.py --scripted --render ansi     # عرض نصي داخل الطرفية
python train/play.py --random  --render ansi      # حركات عشوائية

# قياسات الفيزياء للمقارنة مع اللعبة الحقيقية
python tools/measure.py

# الاختبارات
python -m pytest tests -q
```

### البوت المرجعي (`sideswipe/baseline.py`)

سياسة هيوريستية بسيطة: يقف خلف الكرة على الخط بينها وبين مرمى الخصم،
ويتحكم في السرعة (P-control) بحيث يفرمل قبل الكرة ولا يتجاوزها، ويقفز عندما
تكون الكرة عالية وقريبة. النتيجة المقاسة: **10/10 أهداف** في Free Play،
و**6-0** ضد النسخة البرتقالية منه.

هذا هو خط الأساس الذي يجب أن يتفوّق عليه أي بوت مدرَّب.

### تدريب سياسة عصبية

```powershell
# 1) تقليد السلوك من البوت المرجعي (بداية سريعة)
python train/bc.py --episodes 60 --epochs 400 --out train/policy.npz

# 2) صقل بـ REINFORCE + baseline (ملف واحد، numpy فقط)
python train/reinforce.py --episodes 250 --seconds 15

# 3) عدة seeds بالتوازي واختيار الأفضل
python train/sweep.py --seeds 0 1 2 3 --episodes 250 --seconds 15
```

> **ملاحظة صريحة:** مدرّب REINFORCE المرفق بسيط ومتقلّب — يعتمد على الحظ في
> الـ seed أحياناً، وتقليد السلوك (BC) لا يعيد إنتاج البوت الهيوريستي بدقة كافية
> (فرق 0.065 في الحركة يغيّر نتيجة الهجمة). للتدريب الجدّي استخدم PPO من
> Stable-Baselines3 على نفس البيئة؛ واجهة Gymnasium قياسية وجاهزة.

```python
from sideswipe import SideswipeEnv
from stable_baselines3 import PPO

env = SideswipeEnv(action_mode="box", frame_skip=3, opponent="scripted")
PPO("MlpPolicy", env, verbose=1).learn(1_000_000)
```

---

## هيكل المشروع

```
physics.json            كل الثوابت المستخرجة + مصدرها + هندسة الملعبين + القيم القابلة للمعايرة
sideswipe/
  data.py               تحميل الثوابت واختيار الملعب
  arena_spec.py         هندسة الملعبين (ArenaSpec: basic / longfield)
  curves.py             تقييم FRichCurve (خطي)
  world.py              وحدات، فئات التصادم، raycast، تجاوزات التلامس
  arena.py              بناء الملعب من سلاسل Box2D
  vehicle.py            فيزياء السيارة (قيادة/قفز/دودج/بوست/تعليق)
  env.py                بيئة Gymnasium
  baseline.py           البوت الهيوريستي المرجعي
  policy.py             شبكات numpy (للمدرّب التجريبي فقط)
  render.py             عرض matplotlib
train/
  bc.py                 تقليد السلوك من البوت المرجعي
  reinforce.py          مدرّب REINFORCE + GAE
  sweep.py              عدة seeds بالتوازي واختيار الأفضل
  play.py               تشغيل البوت/السياسة
tools/
  measure.py            قياسات قابلة للمقارنة مع اللعبة
  ue4x.py               قارئ UE4.27 المستخدم في الاستخراج
tests/
  test_physics.py       اختبارات الثوابت والسلوك الأساسي على الملعبين
  test_arenas.py        عزل هندسة basic/longfield في كل الأنظمة
docs/
  PHYSICS.md            مرجع الفيزياء مع مصدر كل رقم
  CALIBRATION.md        معايرة القيم التقديرية
```

## كيف استُخرجت القيم

فكّ الـ APK → `assets/main.obb.png` (ملف ZIP) → pak v11 واحد (24,240 مدخلاً،
2.55 GB) → فهرسة كل الأصول (8,892 uasset) → قراءة جداول التصدير والخصائص
الموسومة. الأصول التي تحوي فيزياء اللعبة:

| الأصل | المدخل |
|---|---|
| `DefaultEngine.ini` | الجاذبية، 30 Hz، تجميع الاحتكاك |
| `BP_Ball` + `Ball2DBodyComponent_RL` | نصف القطر، الارتداد، السقوف |
| `BP_Vehicle`, `BP_DefaultVehiclePhysicsData`, `BP_VehicleSimData_*` | القيادة، القفز، التعليق |
| `Curve_BrakeForce`, `Curve_NormalizedDriveForce`, `Curve_MaxGroundSpeed` | منحنيات القوة |
| `2DCollisionDefs` | مصفوفة التصادم |
| `SM_BSC_Field_*`, `SM_LongField_*` | أبعاد الملعبين |
| `BP_World`, `Prefab_Spline_C` | طريقة بناء سلاسل التصادم (المشفّرة) |
