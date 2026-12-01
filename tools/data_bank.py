import json, math
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.comments import Comment

rng = np.random.default_rng(5101)
import os, sys, subprocess, shutil, tempfile
os.chdir(os.path.dirname(os.path.abspath(__file__)))
_SRC = json.load(open('data_src.json')); FT = _SRC['FT']; OD = _SRC['OD']   # точные данные уроков 9.3–9.8 (stillborn, enrich, offset, bites)
inv = lambda l: 1 / (1 + np.exp(-l))

# ---------- fitting helpers (to report what R will show) ----------
def ols(X, y):
    X = np.column_stack([np.ones(len(y))] + list(X)); b = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ b; s = math.sqrt(r @ r / (len(y) - X.shape[1])); return b, s
def glm(X, y, fam, n=None, off=None):
    X = np.column_stack([np.ones(len(y))] + list(X)); off = np.zeros(len(y)) if off is None else off
    b = np.zeros(X.shape[1])
    if fam == 'pois': b[0] = math.log(y.mean() + 1e-9)
    for _ in range(100):
        eta = X @ b + off
        if fam == 'pois': mu = np.exp(eta); w = mu; z = eta - off + (y - mu) / mu
        else:
            p = inv(eta); w = n * p * (1 - p); z = eta + (y - n * p) / w
        bn = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * z))
        if np.max(abs(bn - b)) < 1e-10: b = bn; break
        b = bn
    return b
F2 = lambda v, d=3: f'{v:.{d}f}'.replace('.', ',').replace('-', '−')
def en(Xl, sd):
    """noise orthogonal to X with residual SD = sd, so lm reproduces the lesson coefficients"""
    n_ = len(Xl[0]); X = np.column_stack([np.ones(n_)] + [np.asarray(x, float) for x in Xl]); e = rng.normal(0, 1, n_)
    e = e - X @ np.linalg.lstsq(X, e, rcond=None)[0]; return e * sd / math.sqrt(e @ e / (n_ - X.shape[1]))

SHEETS = []
def sheet(name, day, title, code, row_is, cols, rows, fitted, notes, n_note=None, extra=None, sec='glm'):
    SHEETS.append(dict(name=name, day=day, title=title, code=code, row_is=row_is, cols=cols, rows=rows, fitted=fitted, notes=notes, extra=extra or [], sec=sec))

# role: ID, X, Y, N (trials/volume), H (helper formula, not needed in R)
# cols: (name, role, description, number_format, formula_template or None)

# 1 SLR
n = 30; wean = np.round(rng.uniform(4.7, 8.3, n), 1); w70 = np.round(11.556 + 2.4597 * wean + en([wean], 2.047), 1)
b, s = ols([wean], w70)
sheet('1 lm', 'День 1–3', 'Простая линейная регрессия: масса в 70 дней от массы при отъёме',
      'fit <- lm(w70 ~ wean, data = piglets)', 'один поросёнок (по одному из каждого гнезда)',
      [('piglet', 'ID', 'номер поросёнка', '0', None), ('wean', 'X', 'масса при отъёме, кг', '0.0', None), ('w70', 'Y', 'масса в 70 дней, кг', '0.0', None)],
      [[i + 1, wean[i], w70[i]] for i in range(n)],
      f'b₀ = {F2(b[0],2)}, b₁ = {F2(b[1],3)}, s = {F2(s,2)}',
      ['Y — непрерывное число (кг) → lm.', 'X тоже число. Обе переменные просто столбцы «как есть».', 'Прогноз: predict(fit, data.frame(wean = 6), interval = "prediction").'])

# 4.3 log(Y)
n = 24; week = np.arange(1, 25); titre = np.round(np.exp(7.599 - 0.1537 * week + en([week], 0.2936))).astype(int)
b, s = ols([week], np.log(titre))
sheet('4.3 log(Y)', 'День 4', 'log(Y): титр антител по неделям после вакцинации',
      'fit <- lm(log(titre) ~ week, data = vacc)', 'одна свинья (кровь взята на своей неделе)',
      [('pig', 'ID', 'номер свиньи', '0', None), ('week', 'X', 'неделя после вакцинации', '0', None), ('titre', 'Y', 'титр антител (как из лаборатории)', '0', None),
       ('ln_titre', 'H', 'ln(titre) — только для показа', '0.000', '=LN(C{r})')],
      [[i + 1, int(week[i]), int(titre[i])] for i in range(n)],
      f'b₀ = {F2(b[0],3)}, b₁ = {F2(b[1],4)} (шкала ln); e^b₁ = {F2(math.exp(b[1]),3)} — медиана титра в … раз за неделю',
      ['В данных Y хранится КАК ЕСТЬ (титр), логарифм пишешь в формуле R: log(titre).', 'Столбец ln_titre — только чтобы увидеть, что считает R. В файл для R его класть не нужно.'])

# 4.4 log(X)
premix = np.repeat([0.5, 1, 2, 4, 8], 8); n = len(premix)
liveborn = np.clip(np.round(10 + 1.2 * np.log(premix) + en([np.log(premix)], 1.6)), 4, 20).astype(int)
b, s = ols([np.log(premix)], liveborn.astype(float))
sheet('4.4 log(X)', 'День 4', 'log(X): живорождённые и доза премикса (дозы идут удвоением)',
      'fit <- lm(liveborn ~ log(premix), data = sows)', 'одна свиноматка',
      [('sow', 'ID', 'номер свиноматки', '0', None), ('premix', 'X', 'премикс, кг на тонну корма', '0.0', None), ('liveborn', 'Y', 'живорождённых в гнезде', '0', None),
       ('ln_premix', 'H', 'ln(premix) — только для показа', '0.000', '=LN(B{r})')],
      [[i + 1, premix[i], int(liveborn[i])] for i in range(n)],
      f'b₀ = {F2(b[0],2)}, b₁ = {F2(b[1],2)}; на удвоение дозы: b₁ × 0,693 = {F2(b[1]*0.693,2)} поросёнка',
      ['X в данных — обычная доза (кг/т). Логарифм — в формуле: log(premix).', 'Повторы X (по 8 свиноматок на дозу) — нормально и даже полезно (проверка lack-of-fit).'])

# 4.5 log-log
n = 40; bw = np.round(rng.uniform(10, 120, n), 1); feed = np.round(np.exp(-2.292 + 0.784 * np.log(bw) + en([np.log(bw)], 0.082)), 2)
b, s = ols([np.log(bw)], np.log(feed))
sheet('4.5 log-log', 'День 4', 'log–log: потребление корма и масса тела',
      'fit <- lm(log(feed) ~ log(bw), data = pigs)', 'одна свинья',
      [('pig', 'ID', 'номер свиньи', '0', None), ('bw', 'X', 'масса тела, кг', '0.0', None), ('feed', 'Y', 'потребление корма, кг/сут', '0.00', None),
       ('ln_bw', 'H', 'ln(bw) — только для показа', '0.000', '=LN(B{r})'), ('ln_feed', 'H', 'ln(feed) — только для показа', '0.000', '=LN(C{r})')],
      [[i + 1, bw[i], feed[i]] for i in range(n)],
      f'b₁ = {F2(b[1],3)}; при удвоении массы корм × 2^b₁ = {F2(2**b[1],2)}',
      ['И Y, и X в данных — обычные числа. Оба логарифма пишешь в формуле.'])

# 5.3 / 10.1 repeated X, lack-of-fit
light = np.repeat([0.4, 0.8, 1.2, 1.6, 2.0], 15); n = len(light)
infect = np.round(15.2 - 5.25 * light + en([light], 0.91), 1)
b, s = ols([light], infect)
sheet('5.3 повторы X', 'День 5, 10', 'Повторы X: % поражения листа и уровень света (lack-of-fit)',
      'fit <- lm(infect ~ light, data = leaves)\nfitA <- lm(infect ~ factor(light), data = leaves)\nanova(fit, fitA)', 'одно растение',
      [('plant', 'ID', 'номер растения', '0', None), ('light', 'X', 'уровень света (5 уровней)', '0.0', None), ('infect', 'Y', '% поражённой площади листа', '0.0', None)],
      [[i + 1, light[i], infect[i]] for i in range(n)],
      f'прямая: b₀ = {F2(b[0],2)}, b₁ = {F2(b[1],2)}',
      ['Один и тот же столбец light можно взять как число (прямая) или как группы factor(light) (ANOVA) — так и делают lack-of-fit тест.', 'Без повторов X lack-of-fit сделать нельзя.'])

# 8 logistic 0/1
n = 400; wean8 = np.round(rng.uniform(3.5, 9.0, n), 1); died = (rng.uniform(size=n) < inv(1.26 - 0.551 * wean8)).astype(int)
b = glm([wean8], died.astype(float), 'bin', n=np.ones(n))
sheet('8 логист 0-1', 'День 8', 'Логистическая 0/1: пал ли поросёнок после отъёма',
      'fit <- glm(died ~ wean, family = binomial, data = weaners)', 'один поросёнок',
      [('piglet', 'ID', 'номер поросёнка', '0', None), ('wean', 'X', 'масса при отъёме, кг', '0.0', None), ('died', 'Y', '1 = пал за 3 недели, 0 = выжил', '0', None)],
      [[i + 1, wean8[i], int(died[i])] for i in range(n)],
      f'b₀ = {F2(b[0],3)}, b₁ = {F2(b[1],3)}; OR на +1 кг = {F2(math.exp(b[1]),3)}; пало {died.sum()} из {n}',
      ['Y — только 0 и 1. «1» — то событие, вероятность которого моделируем (пал).', 'Если в данных «да/нет» текстом — сделай 0/1 или factor; R моделирует вероятность второго уровня.'])

# 8.7 logistic factor (exact counts)
rows = []; i = 0
for grp, alive, dead in (('no', 255, 45), ('yes', 276, 24)):
    for k in range(alive + dead):
        i += 1; rows.append([i, grp, 1 if k < dead else 0])
order = rng.permutation(len(rows)); rows = [[j + 1, rows[o][1], rows[o][2]] for j, o in enumerate(order)]
sheet('8.7 логист фактор', 'День 8', 'Логистическая с группой: вакцина и падёж (опыт, 600 поросят)',
      'fit <- glm(died ~ vacc, family = binomial, data = trial)\ntable(trial$vacc, trial$died)', 'один поросёнок',
      [('piglet', 'ID', 'номер поросёнка', '0', None), ('vacc', 'X', 'привит: no / yes (группа, текстом)', '@', None), ('died', 'Y', '1 = пал, 0 = выжил', '0', None)],
      rows, f'b₀ = ln(45/255) = {F2(math.log(45/255),4)}; b(vaccyes) = {F2(math.log((24/276)/(45/255)),4)}; OR = {F2((24/276)/(45/255),3)}',
      ['X — группа, хранится текстом (no/yes). R сам сделает столбец 0/1 vaccyes; опорный уровень — первый по алфавиту (no).', 'Ниже в этой колонке — те же 600 поросят, сжатые в 2 строки «k из N». Модель по ним даст те же коэффициенты.'],
      extra=[dict(title='Те же данные в виде «k из N»', head=['vacc', 'dead', 'alive', 'n'], fmt='0',
                 rows=[['no', '=COUNTIFS($B${N1}:$B${NL},"no",$C${N1}:$C${NL},1)', '=COUNTIFS($B${N1}:$B${NL},"no",$C${N1}:$C${NL},0)', '={P1}{R0}+{P2}{R0}'],
                       ['yes', '=COUNTIFS($B${N1}:$B${NL},"yes",$C${N1}:$C${NL},1)', '=COUNTIFS($B${N1}:$B${NL},"yes",$C${N1}:$C${NL},0)', '={P1}{R1}+{P2}{R1}']],
                 code='glm(cbind(dead, alive) ~ vacc, family = binomial)')])

# 9.2 k of N
hours = np.r_[2, 5, 5, 12, np.round(rng.uniform(1, 13, 20))].astype(int); placed = np.r_[200, 20, 250, 220, rng.integers(180, 261, 20)].astype(int)
dead = np.r_[0, 1, 5, 12, rng.binomial(placed[4:], inv(-4.679 + 0.1424 * hours[4:]))].astype(int)
b = glm([hours.astype(float)], dead.astype(float), 'bin', n=placed.astype(float))
sheet('9.2 k из N', 'День 9', 'Биномиальная «k из N»: павшие в пути из числа погруженных',
      'fit <- glm(cbind(dead, placed - dead) ~ hours, family = binomial, data = trucks)', 'одна машина (рейс)',
      [('truck', 'ID', 'рейс (A–D — машины из урока 9.2)', '@', None), ('hours', 'X', 'часов в дороге', '0', None), ('placed', 'N', 'погрузили свиней (N)', '0', None), ('dead', 'Y', 'пало в пути (k)', '0', None),
       ('alive', 'H', 'placed − dead — R считает в формуле', '0', '=C{r}-D{r}')],
      [[('A', 'B', 'C', 'D')[i] if i < 4 else str(i + 1), int(hours[i]), int(placed[i]), int(dead[i])] for i in range(24)],
      f'b₀ = {F2(b[0],3)}, b₁ = {F2(b[1],4)}; OR за час = {F2(math.exp(b[1]),3)}',
      ['Y — это пара: k (пало) и N (погрузили). Оба столбца обязательны.', 'Доля dead/placed отдельным столбцом не нужна и в модель не идёт.'])

# 9.3 Poisson exact
S = FT['S']; parity = np.repeat(np.arange(1, 9), 10)
sheet('9.3 Пуассон', 'День 9', 'Пуассон: мертворождённые и номер опороса (данные урока 9.3–9.5)',
      'fit <- glm(stillborn ~ parity, family = poisson, data = sows)', 'одна свиноматка (одно гнездо)',
      [('sow', 'ID', 'номер свиноматки', '0', None), ('parity', 'X', 'номер опороса', '0', None), ('stillborn', 'Y', 'мертворождённых в гнезде', '0', None)],
      [[i + 1, int(parity[i]), int(S['y'][i])] for i in range(80)],
      'точно как в уроке: b₀ = −0,4323, b₁ = 0,1584; Residual deviance 85,97 на 78 df',
      ['Y — счёт 0, 1, 2… Нули оставляем как есть (их 22).', 'Никакого log(stillborn) ни в данных, ни в формуле.'])

# 9.6 Poisson factor exact
E = FT['E']; enrich = ['none'] * 20 + ['straw'] * 20 + ['toys'] * 20
sheet('9.6 Пуассон фактор', 'День 9', 'Пуассон с группой: укусы хвоста и обогащение среды (данные урока 9.6)',
      'fit <- glm(bites ~ enrich, family = poisson, data = pens)\ntapply(pens$bites, pens$enrich, mean)', 'один станок (неделя наблюдения)',
      [('pen', 'ID', 'номер станка', '0', None), ('enrich', 'X', 'none / straw / toys (группа, текстом)', '@', None), ('bites', 'Y', 'укусов хвоста за неделю', '0', None)],
      [[i + 1, enrich[i], int(E['y'][i])] for i in range(60)],
      'точно как в уроке: средние 6,0 / 2,5 / 4,0; b₀ = 1,7918, straw −0,8755, toys −0,4055',
      ['Группа — один текстовый столбец, а не три столбца 0/1: индикаторы R делает сам.'])

# 9.7 offset exact
O = FT['O']; zinc = ['no'] * 20 + ['yes'] * 20
sheet('9.7 offset', 'День 9', 'Пуассон с offset: случаи диареи в станках разного размера (данные урока 9.7)',
      'fit <- glm(cases ~ zinc + offset(log(pigs)), family = poisson, data = pens)', 'один станок за 2 недели',
      [('pen', 'ID', 'номер станка', '0', None), ('zinc', 'X', 'оксид цинка: no / yes', '@', None), ('pigs', 'N', 'поросят в станке (объём для offset)', '0', None), ('cases', 'Y', 'случаев диареи за 2 недели', '0', None),
       ('rate', 'H', 'cases / pigs — только для показа', '0.000', '=D{r}/C{r}')],
      [[i + 1, zinc[i], int(O['pigs'][i]), int(O['y'][i])] for i in range(40)],
      'точно как в уроке: b₀ = −1,2321 (e^b₀ = 0,292 случая на поросёнка), zinc −0,6004',
      ['Y — счёт в станке; объём (pigs) — отдельный столбец, в модель идёт как offset(log(pigs)).', 'Частоту cases/pigs в модель НЕ подают — Пуассон работает со счётами.'])

# 9.8 overdispersion exact
sheet('9.8 передисперсия', 'День 9', 'Передисперсия: укусы хвоста и площадь на голову (данные урока 9.8)',
      'fit  <- glm(bites ~ space, family = poisson, data = pens)\ndeviance(fit) / df.residual(fit)\nfitq <- glm(bites ~ space, family = quasipoisson, data = pens)\nfitnb <- MASS::glm.nb(bites ~ space, data = pens)', 'один станок',
      [('pen', 'ID', 'номер станка', '0', None), ('space', 'X', 'площадь на голову, м²', '0.00', None), ('bites', 'Y', 'укусов хвоста за неделю', '0', None)],
      [[i + 1, OD['sp'][i], int(OD['y'][i])] for i in range(50)],
      'точно как в уроке: Пуассон 139,47 / 48 = 2,91; φ = 2,595; NB θ = 2,03',
      ['По виду данные такие же, как у обычного Пуассона. Передисперсию видно не в таблице, а после подгонки (deviance / df).'])

# 11 MLR
n = 60; age = rng.integers(19, 30, n); litter = rng.integers(8, 16, n)
wean11 = np.round(2.389 + 0.2542 * age - 0.2782 * litter + en([age, litter], 0.353), 2)
b, s = ols([age.astype(float), litter.astype(float)], wean11)
sheet('11 множественная', 'День 11–12', 'Множественная регрессия: масса при отъёме от возраста и размера гнезда',
      'fit <- lm(wean ~ age + litter, data = litters)\nanova(fit)', 'одно гнездо (средний поросёнок)',
      [('litter_id', 'ID', 'номер гнезда', '0', None), ('age', 'X', 'возраст при отъёме, дней (X₁)', '0', None), ('litter', 'X', 'поросят в гнезде (X₂)', '0', None), ('wean', 'Y', 'средняя масса при отъёме, кг', '0.00', None)],
      [[i + 1, int(age[i]), int(litter[i]), wean11[i]] for i in range(n)],
      f'b₀ = {F2(b[0],3)}, age {F2(b[1],4)}, litter {F2(b[2],4)}, s = {F2(s,3)}',
      ['Несколько X — несколько столбцов рядом. Y по-прежнему один.', 'Порядок X в формуле важен для anova (Type I), но не для summary.'])

# 13 ANCOVA
n = 45; diet = np.repeat(['CTRL', 'ACID', 'PRO'], 15); start = np.round(rng.uniform(6, 10, n), 1)
eff = {'CTRL': 0, 'ACID': 18.8, 'PRO': 32.1}
dA = (diet == 'ACID').astype(float); dP = (diet == 'PRO').astype(float)
adg = np.round(246.934 + 24.218 * start + 18.821 * dA + 32.127 * dP + en([start, dA, dP], 14)).astype(int)
b, s = ols([start, dA, dP], adg.astype(float))
perm = rng.permutation(n)
sheet('13 группы ANCOVA', 'День 13', 'Группы + число (ANCOVA): привес, стартовая масса и рацион',
      'pens$diet <- factor(pens$diet, levels = c("CTRL", "ACID", "PRO"))\nfit  <- lm(adg ~ start + diet, data = pens)\nfitI <- lm(adg ~ start * diet, data = pens)   # взаимодействие\nanova(fit, fitI)', 'один станок',
      [('pen', 'ID', 'номер станка', '0', None), ('start', 'X', 'масса на старте, кг', '0.0', None), ('diet', 'X', 'рацион: CTRL / ACID / PRO (группа)', '@', None), ('adg', 'Y', 'среднесуточный привес, г/сут', '0', None),
       ('dietACID', 'H', '0/1 — так R видит группу', '0', '=IF(C{r}="ACID",1,0)'), ('dietPRO', 'H', '0/1 — так R видит группу', '0', '=IF(C{r}="PRO",1,0)')],
      [[j + 1, start[i], diet[i], int(adg[i])] for j, i in enumerate(perm)],
      f'b₀ = {F2(b[0],1)}, start {F2(b[1],2)}, dietACID {F2(b[2],1)}, dietPRO {F2(b[3],1)}',
      ['Группа — один текстовый столбец diet. Столбцы dietACID/dietPRO справа показывают, что R делает сам (13.1): в данные их не кладут.', 'Опорный уровень CTRL задан строкой factor(…, levels = …); иначе R взял бы ACID (первый по алфавиту).'])

# 15 quadratic
n = 32; temp = np.round(rng.uniform(16, 28, n), 1)
adg15 = np.round(-511.95 + 118.38 * temp - 2.6451 * temp ** 2 + en([temp, temp ** 2], 31.2)).astype(int)
b, s = ols([temp, temp ** 2], adg15.astype(float))
sheet('15 квадратичная', 'День 15', 'Кривая (квадратичная): привес и температура в комнате',
      'fit <- lm(adg ~ temp + I(temp^2), data = rooms)', 'одна комната (среднее по поросятам)',
      [('room', 'ID', 'номер комнаты', '0', None), ('temp', 'X', 'температура, °C', '0.0', None), ('adg', 'Y', 'среднесуточный привес, г/сут', '0', None),
       ('temp2', 'H', 'temp² — R делает сам через I(temp^2)', '0.00', '=B{r}^2')],
      [[i + 1, temp[i], int(adg15[i])] for i in range(n)],
      f'b₀ = {F2(b[0],1)}, temp {F2(b[1],2)}, temp² {F2(b[2],3)}; оптимум −b₁/(2b₂) = {F2(-b[1]/(2*b[2]),1)} °C',
      ['X — одна температура. Квадрат в данные не кладут: I(temp^2) в формуле.'])


# ================= NEW SHEETS =================
from scipy import stats as SS
for S_ in SHEETS:
    S_['sec'] = 'lm' if S_['name'] in ('1 lm', '4.3 log(Y)', '4.4 log(X)', '4.5 log-log', '5.3 повторы X', '11 множественная', '13 группы ANCOVA', '15 квадратичная') else 'glm'
def shuffle_rows(rows):
    o = rng.permutation(len(rows)); return [rows[i] for i in o]
def ex_noise(groups, sd):
    """noise with mean 0 within every group and pooled SD = sd"""
    g = np.asarray(groups); e = rng.normal(0, 1, len(g))
    for v in np.unique(g): e[g == v] -= e[g == v].mean()
    k = len(np.unique(g)); return e * sd / math.sqrt(e @ e / (len(g) - k))

# ---- A1: lm with categorical X (3 levels), exact lesson numbers ----
diet = np.repeat(['CTRL', 'ACID', 'PRO'], 15); mu = {'CTRL': 450.2, 'ACID': 456.267, 'PRO': 466.667}
adgA = np.round(np.array([mu[d] for d in diet]) + ex_noise(diet, 31.27)).astype(int)
gm = {d: adgA[diet == d].mean() for d in ('CTRL', 'ACID', 'PRO')}
rr = lambda a, b: f'$C${a}:$C${b}'
sheet('A1 lm X-группа', 'День 13', 'Линейная регрессия, X — группа: привес и рацион (3 уровня) = однофакторный ANOVA',
      'pens$diet <- factor(pens$diet, levels = c("CTRL", "ACID", "PRO"))\nfit <- lm(adg ~ diet, data = pens)\nanova(fit)          # то же, что aov(adg ~ diet)', 'один станок',
      [('pen', 'ID', 'номер станка', '0', None), ('diet', 'X', 'рацион: CTRL / ACID / PRO (группа, текстом)', '@', None), ('adg', 'Y', 'среднесуточный привес, г/сут', '0', None),
       ('dietACID', 'H', '0/1 — так R видит группу', '0', '=IF(B{r}="ACID",1,0)'), ('dietPRO', 'H', '0/1 — так R видит группу', '0', '=IF(B{r}="PRO",1,0)')],
      [[i + 1, diet[i], int(adgA[i])] for i in range(45)],
      f'(Intercept) = среднее CTRL = {F2(gm["CTRL"],1)}; dietACID = {F2(gm["ACID"]-gm["CTRL"],1)}; dietPRO = {F2(gm["PRO"]-gm["CTRL"],1)} (в уроке 450,2; 6,07; 16,47)',
      ['X — одна текстовая колонка с группой. R делает из неё столбцы 0/1 (dietACID, dietPRO); опорная группа (CTRL) своего столбца не получает.',
       'Коэффициенты = разницы средних с опорной группой; (Intercept) = среднее опорной. Проверь по таблице средних ниже.',
       'Строки отсортированы по группам — так удобнее считать средние; R порядок строк не важен.'],
      extra=[dict(title='Средние групп = коэффициенты lm', head=['группа', 'среднее', 'минус CTRL', 'n'], fmt='0.0',
                  rows=[['CTRL', f'=AVERAGE({rr(8,22)})', '={P1}{R0}-$' + '{P1}$' + '{R0}', f'=COUNT({rr(8,22)})'],
                        ['ACID', f'=AVERAGE({rr(23,37)})', '={P1}{R1}-$' + '{P1}$' + '{R0}', f'=COUNT({rr(23,37)})'],
                        ['PRO', f'=AVERAGE({rr(38,52)})', '={P1}{R2}-$' + '{P1}$' + '{R0}', f'=COUNT({rr(38,52)})']],
                  code='tapply(pens$adg, pens$diet, mean)')], sec='lm')

# ---- A2: two categorical X ----
dietB = np.repeat(['CTRL', 'PRO'], 24); sex = np.tile(np.repeat(['barrow', 'gilt'], 12), 2)
cell = np.char.add(dietB, sex)
adgB = np.round(445 + 20 * (dietB == 'PRO') + 25 * (sex == 'barrow') + ex_noise(cell, 28)).astype(int)
Xb = [(dietB == 'PRO').astype(float), (sex == 'gilt').astype(float)]; bB, sB = ols(Xb, adgB.astype(float))
sheet('A2 lm два фактора', 'День 12–13', 'Линейная регрессия с двумя группами: рацион и пол (двухфакторный ANOVA)',
      'fit  <- lm(adg ~ diet + sex, data = pigs)\nfitI <- lm(adg ~ diet * sex, data = pigs)   # + взаимодействие\nanova(fit, fitI)', 'одна свинья',
      [('pig', 'ID', 'номер свиньи', '0', None), ('diet', 'X', 'рацион: CTRL / PRO', '@', None), ('sex', 'X', 'пол: barrow (боров) / gilt (свинка)', '@', None), ('adg', 'Y', 'привес, г/сут', '0', None)],
      [[i + 1, dietB[i], sex[i], int(adgB[i])] for i in range(48)],
      f'(Intercept) = {F2(bB[0],1)} (CTRL, barrow); dietPRO = {F2(bB[1],1)}; sexgilt = {F2(bB[2],1)}',
      ['Два X-группы — два текстовых столбца. Опорные уровни по алфавиту: CTRL и barrow.', 'Каждая комбинация (рацион × пол) встречается 12 раз — сбалансированный план.'],
      extra=[dict(title='Средние по ячейкам (AVERAGEIFS)', head=['', 'barrow', 'gilt'], fmt='0.0',
                  rows=[['CTRL', '=AVERAGEIFS($D${N1}:$D${NL},$B${N1}:$B${NL},"CTRL",$C${N1}:$C${NL},"barrow")', '=AVERAGEIFS($D${N1}:$D${NL},$B${N1}:$B${NL},"CTRL",$C${N1}:$C${NL},"gilt")'],
                        ['PRO', '=AVERAGEIFS($D${N1}:$D${NL},$B${N1}:$B${NL},"PRO",$C${N1}:$C${NL},"barrow")', '=AVERAGEIFS($D${N1}:$D${NL},$B${N1}:$B${NL},"PRO",$C${N1}:$C${NL},"gilt")']],
                  code='with(pigs, tapply(adg, list(diet, sex), mean))')], sec='lm')

# ---- T1: two-sample t ----
dT = np.repeat(['CTRL', 'PRO'], 20); adgT = np.round(np.where(dT == 'CTRL', 452, 474) + ex_noise(dT, 30)).astype(int)
tt = SS.ttest_ind(adgT[dT == 'PRO'], adgT[dT == 'CTRL'])
sheet('T1 t-тест 2 группы', 'доп.', 't-тест для двух независимых групп: привес на двух рационах',
      't.test(adg ~ diet, data = pens, var.equal = TRUE)\nsummary(lm(adg ~ diet, data = pens))   # тот же p', 'один станок (разные станки в группах)',
      [('pen', 'ID', 'номер станка', '0', None), ('diet', 'X', 'группа: CTRL / PRO', '@', None), ('adg', 'Y', 'привес, г/сут', '0', None)],
      [[i + 1, dT[i], int(adgT[i])] for i in range(40)],
      f'разница средних PRO − CTRL = {F2(adgT[dT=="PRO"].mean()-adgT[dT=="CTRL"].mean(),1)}; t = {F2(tt.statistic,2)}, df = 38, p = {F2(tt.pvalue,4)}',
      ['«Длинный» формат: один столбец с группой, один с Y. Так данные хранят и для t-теста, и для lm.', 'Это та же модель, что lm(adg ~ diet): наклон dietPRO = разница средних, его t и p = t-тест.', 'Группы независимые: в каждой свои животные — ID пары не нужен.'],
      extra=[dict(title='Расчёт t-теста формулами', head=['', 'CTRL', 'PRO'], fmt='0.00',
                  rows=[['n', '=COUNT($C$8:$C$27)', '=COUNT($C$28:$C$47)'], ['среднее', '=AVERAGE($C$8:$C$27)', '=AVERAGE($C$28:$C$47)'], ['SD', '=STDEV($C$8:$C$27)', '=STDEV($C$28:$C$47)'],
                        ['разница', '={P2}{R1}-{P1}{R1}', ''], ['s pooled', '=SQRT((({P1}{R0}-1)*{P1}{R2}^2+({P2}{R0}-1)*{P2}{R2}^2)/({P1}{R0}+{P2}{R0}-2))', ''],
                        ['SE разницы', '={P1}{R4}*SQRT(1/{P1}{R0}+1/{P2}{R0})', ''], ['t', '={P1}{R3}/{P1}{R5}', ''], ['p (TTEST)', '=TTEST($C$8:$C$27,$C$28:$C$47,2,2)', '']],
                  code=None)], sec='t')

# ---- T2: paired t ----
n2 = 15; before = np.round(rng.uniform(18, 35, n2), 1); after = np.round(before + 6 + rng.normal(0, 4, n2), 1)
tp = SS.ttest_rel(after, before)
sheet('T2 t-тест парный', 'доп.', 'Парный t-тест: кортизол у одних и тех же свиней до и после перевозки',
      't.test(cort$after, cort$before, paired = TRUE)\n# то же: t.test(cort$after - cort$before)', 'одна свинья (два измерения)',
      [('pig', 'P', 'номер свиньи — связывает «до» и «после»', '0', None), ('before', 'Y', 'кортизол до, нмоль/л', '0.0', None), ('after', 'Y', 'кортизол после, нмоль/л', '0.0', None),
       ('diff', 'H', 'after − before — тест работает с этой разницей', '0.0', '=C{r}-B{r}')],
      [[i + 1, before[i], after[i]] for i in range(n2)],
      f'средняя разница = {F2((after-before).mean(),2)}; t = {F2(tp.statistic,2)}, df = {n2-1}, p = {tp.pvalue:.1e}',
      ['«Широкий» формат: одна строка = одно животное, два столбца измерений. Главное — пара в одной строке.', 'Парный t-тест = одновыборочный t-тест для столбца diff (H₀: средняя разница = 0).',
       'В «длинном» формате (pig, time, cortisol) обязателен столбец pig — иначе R не поймёт, кто с кем в паре.'],
      extra=[dict(title='Расчёт по разницам', head=['', 'значение'], fmt='0.000',
                  rows=[['n', '=COUNT($D$8:$D$22)'], ['средняя разница', '=AVERAGE($D$8:$D$22)'], ['SD разниц', '=STDEV($D$8:$D$22)'], ['SE', '={P1}{R2}/SQRT({P1}{R0})'], ['t', '={P1}{R1}/{P1}{R3}'], ['p (TTEST парный)', '=TEXT(TTEST($B$8:$B$22,$C$8:$C$22,2,1),"0.0E+00")']],
                  code=None)], sec='t')

# ---- T3: one-sample t ----
n3 = 25; ph = np.round(5.68 + ex_noise(np.zeros(n3), 0.14), 2); t3 = SS.ttest_1samp(ph, 5.6)
sheet('T3 t-тест 1 выборка', 'доп.', 'Одновыборочный t-тест: pH мяса через 24 ч против нормы 5,6',
      't.test(carc$ph, mu = 5.6)', 'одна туша',
      [('carcass', 'ID', 'номер туши', '0', None), ('ph', 'Y', 'pH через 24 ч', '0.00', None)],
      [[i + 1, ph[i]] for i in range(n3)],
      f'среднее = {F2(ph.mean(),3)}; t = {F2(t3.statistic,2)}, df = {n3-1}, p = {F2(t3.pvalue,4)}',
      ['Один столбец Y, X нет. Сравнение идёт с числом-нормой (mu), которого в данных нет.'],
      extra=[dict(title='Расчёт', head=['', 'значение'], fmt='0.0000',
                  rows=[['mu (норма)', 5.6], ['n', '=COUNT($B$8:$B$32)'], ['среднее', '=AVERAGE($B$8:$B$32)'], ['SD', '=STDEV($B$8:$B$32)'], ['t', '=({P1}{R2}-{P1}{R0})/({P1}{R3}/SQRT({P1}{R1}))'], ['p', '=TDIST(ABS({P1}{R4}),{P1}{R1}-1,2)']],
                  code=None)], sec='t')

# ---- C1: chi-square independence ----
rows = []
for v, sick in (('no', 38), ('yes', 21)):
    for k in range(100): rows.append([v, 'yes' if k < sick else 'no'])
rows = shuffle_rows(rows); rows = [[i + 1] + r for i, r in enumerate(rows)]
O = np.array([[62, 38], [79, 21]]); chi_nc = SS.chi2_contingency(O, correction=False); chi_c = SS.chi2_contingency(O)
cnt = lambda a, b: f'=COUNTIFS($B${{N1}}:$B${{NL}},"{a}",$C${{N1}}:$C${{NL}},"{b}")'
sheet('C1 χ² независимость', 'доп.', 'χ² на независимость (таблица 2×2): вакцинация и диарея',
      'tab <- table(farm$vacc, farm$diarrhoea)\nchisq.test(tab)                   # с поправкой Йейтса\nchisq.test(tab, correct = FALSE)  # без поправки', 'один поросёнок',
      [('piglet', 'ID', 'номер поросёнка', '0', None), ('vacc', 'X', 'привит: no / yes', '@', None), ('diarrhoea', 'Y', 'была диарея: no / yes', '@', None)],
      rows,
      f'χ² = {F2(chi_c[0],3)}, p = {F2(chi_c[1],4)} (Йейтс); без поправки χ² = {F2(chi_nc[0],3)}, p = {F2(chi_nc[1],4)}',
      ['Сырые данные — два текстовых столбца, одна строка = одно животное. Таблицу сопряжённости делает table() (справа — то же формулами).',
       'Для χ² роли X и Y симметричны: тест спрашивает «связаны ли», а не «что от чего». Здесь X — причина-кандидат, Y — исход.',
       'Ожидаемые = итог строки × итог столбца / N. Все ≥ 5 → χ² годится (иначе Фишер, лист C3).'],
      extra=[dict(title='Наблюдаемые (table)', head=['vacc \\ diarrhoea', 'no', 'yes', 'итого'], fmt='0',
                  rows=[['no', cnt('no', 'no'), cnt('no', 'yes'), '={P1}{R0}+{P2}{R0}'], ['yes', cnt('yes', 'no'), cnt('yes', 'yes'), '={P1}{R1}+{P2}{R1}'],
                        ['итого', '={P1}{R0}+{P1}{R1}', '={P2}{R0}+{P2}{R1}', '={P3}{R0}+{P3}{R1}']], code=None),
             dict(title='Ожидаемые при H₀ и χ² без поправки', head=['vacc \\ diarrhoea', 'no', 'yes', ''], fmt='0.00',
                  rows=[['no', '={P3}{Q0}*{P1}{Q2}/{P3}{Q2}', '={P3}{Q0}*{P2}{Q2}/{P3}{Q2}', ''], ['yes', '={P3}{Q1}*{P1}{Q2}/{P3}{Q2}', '={P3}{Q1}*{P2}{Q2}/{P3}{Q2}', ''],
                        ['χ²', '=SUMPRODUCT(({P1}{Q0}:{P2}{Q1}-{P1}{R0}:{P2}{R1})^2/({P1}{R0}:{P2}{R1}))', '', ''], ['p', '=CHIDIST({P1}{R2},1)', '', '']], code=None)], sec='cat')

# ---- C2: goodness of fit ----
col = ['white'] * 126 + ['coloured'] * 34; col = [col[i] for i in rng.permutation(160)]
g = SS.chisquare([34, 126], [40, 120])
sheet('C2 χ² согласие', 'доп.', 'χ² на согласие: окраска поросят F2 против ожидаемого 3 : 1',
      'tab <- table(f2$colour)          # coloured, white — по алфавиту!\nchisq.test(tab, p = c(0.25, 0.75))', 'один поросёнок',
      [('piglet', 'ID', 'номер поросёнка', '0', None), ('colour', 'Y', 'окраска: white / coloured', '@', None)],
      [[i + 1, col[i]] for i in range(160)],
      f'χ² = {F2(g.statistic,3)}, df = 1, p = {F2(g.pvalue,4)}',
      ['Один категориальный столбец. Ожидаемые доли (3 : 1) берутся из теории, а не из данных.', 'Порядок p в R должен совпадать с порядком уровней в table() — по алфавиту: coloured, white.'],
      extra=[dict(title='Наблюдаемые и ожидаемые', head=['окраска', 'наблюдали', 'доля по теории', 'ожидали'], fmt='0.00',
                  rows=[['coloured', '=COUNTIF($B${N1}:$B${NL},"coloured")', 0.25, '={P2}{R0}*({P1}{R0}+{P1}{R1})'], ['white', '=COUNTIF($B${N1}:$B${NL},"white")', 0.75, '={P2}{R1}*({P1}{R0}+{P1}{R1})'],
                        ['χ²', '=({P1}{R0}-{P3}{R0})^2/{P3}{R0}+({P1}{R1}-{P3}{R1})^2/{P3}{R1}', '', ''], ['p', '=CHIDIST({P1}{R2},1)', '', '']], code=None)], sec='cat')

# ---- C3: Fisher ----
rows = [['antibiotic', 'yes']] * 9 + [['antibiotic', 'no']] + [['placebo', 'yes']] * 4 + [['placebo', 'no']] * 6
rows = shuffle_rows(rows); rows = [[i + 1] + r for i, r in enumerate(rows)]
fe = SS.fisher_exact([[1, 9], [6, 4]])
sheet('C3 Фишер', 'доп.', 'Точный тест Фишера: маленькая выборка (20 поросят)',
      'tab <- table(trial$treat, trial$cured)\nfisher.test(tab)', 'один поросёнок',
      [('piglet', 'ID', 'номер поросёнка', '0', None), ('treat', 'X', 'antibiotic / placebo', '@', None), ('cured', 'Y', 'выздоровел: no / yes', '@', None)],
      rows, f'p = {F2(fe.pvalue,4)} (двусторонний); OR по выборке = {F2(fe.statistic,3)} — R покажет условную оценку OR, она немного другая',
      ['Формат данных тот же, что для χ². Разница — в размере: ожидаемые частоты < 5, поэтому χ² неточен и берут Фишера.'],
      extra=[dict(title='Наблюдаемые и ожидаемые', head=['treat \\ cured', 'no', 'yes', 'итого'], fmt='0.0',
                  rows=[['antibiotic', cnt('antibiotic', 'no'), cnt('antibiotic', 'yes'), '={P1}{R0}+{P2}{R0}'], ['placebo', cnt('placebo', 'no'), cnt('placebo', 'yes'), '={P1}{R1}+{P2}{R1}'],
                        ['итого', '={P1}{R0}+{P1}{R1}', '={P2}{R0}+{P2}{R1}', '={P3}{R0}+{P3}{R1}'],
                        ['ожидаемое no', '={P3}{R0}*{P1}{R2}/{P3}{R2}', '← меньше 5 → Фишер', '']], code=None)], sec='cat')

# ---- C4: McNemar ----
pairs = [('pos', 'pos')] * 20 + [('pos', 'neg')] * 12 + [('neg', 'pos')] * 3 + [('neg', 'neg')] * 25
pairs = shuffle_rows(pairs)
mc_ = (12 - 3) ** 2 / (12 + 3); mcc = (abs(12 - 3) - 1) ** 2 / 15
sheet('C4 Мак-Немар', 'доп.', 'Тест Мак-Немара: два метода диагностики на одних и тех же свиньях',
      'tab <- table(test$elisa, test$pcr)\nmcnemar.test(tab)', 'одна свинья (оба теста)',
      [('pig', 'P', 'номер свиньи — оба результата от неё', '0', None), ('elisa', 'Y', 'ELISA: neg / pos', '@', None), ('pcr', 'Y', 'ПЦР: neg / pos', '@', None)],
      [[i + 1, a, b] for i, (a, b) in enumerate(pairs)],
      f'χ² = {F2(mcc,3)} (с поправкой, как в R), df = 1, p = {F2(SS.chi2.sf(mcc,1),4)}',
      ['Парные категориальные данные: оба результата в одной строке. Это не χ² независимости!', 'Тест смотрит только на несогласные пары (pos–neg и neg–pos): 12 против 3.'],
      extra=[dict(title='table(elisa, pcr)', head=['elisa \\ pcr', 'neg', 'pos'], fmt='0',
                  rows=[['neg', '=COUNTIFS($B${N1}:$B${NL},"neg",$C${N1}:$C${NL},"neg")', '=COUNTIFS($B${N1}:$B${NL},"neg",$C${N1}:$C${NL},"pos")'],
                        ['pos', '=COUNTIFS($B${N1}:$B${NL},"pos",$C${N1}:$C${NL},"neg")', '=COUNTIFS($B${N1}:$B${NL},"pos",$C${N1}:$C${NL},"pos")'],
                        ['χ² Мак-Немара', '=(ABS({P2}{R0}-{P1}{R1})-1)^2/({P2}{R0}+{P1}{R1})', '']], code=None)], sec='cat')

# ---- N1: Mann-Whitney ----
dA_ = np.round(rng.gamma(2.0, 2.2, 12) + 1).astype(int); dB_ = np.round(rng.gamma(2.0, 1.2, 12) + 1).astype(int)
dA_[0] = 21
mw = SS.mannwhitneyu(dA_, dB_, alternative='two-sided')
grpN = ['A'] * 12 + ['B'] * 12; daysN = list(dA_) + list(dB_)
rk = '=RANK(C{r},$C$8:$C$31,1)+(COUNTIF($C$8:$C$31,C{r})-1)/2'
sheet('N1 Манн-Уитни', 'доп.', 'Манн–Уитни (Уилкоксон для двух групп): дни до выздоровления при двух схемах лечения',
      'wilcox.test(days ~ treat, data = sick)', 'один поросёнок',
      [('piglet', 'ID', 'номер поросёнка', '0', None), ('treat', 'X', 'схема лечения: A / B', '@', None), ('days', 'Y', 'дней до выздоровления', '0', None), ('rank', 'H', 'ранг среди всех 24 — тест работает с рангами', '0.0', rk)],
      [[i + 1, grpN[i], int(daysN[i])] for i in range(24)],
      f'W = {F2(mw.statistic,1)}, p ≈ {F2(mw.pvalue,4)} (R при связях даст приближённый p и предупреждение)',
      ['Формат как у t-теста для двух групп. Берут, когда Y скошен или с выбросами (здесь один поросёнок болел 21 день), или Y — балл.', 'Сравнивает ранги, поэтому говорят о медианах / «сдвиге распределений», а не о средних.'],
      extra=[dict(title='Медианы и суммы рангов', head=['', 'A', 'B'], fmt='0.0',
                  rows=[['медиана', '=MEDIAN($C$8:$C$19)', '=MEDIAN($C$20:$C$31)'], ['среднее', '=AVERAGE($C$8:$C$19)', '=AVERAGE($C$20:$C$31)'], ['сумма рангов', '=SUM($D$8:$D$19)', '=SUM($D$20:$D$31)'],
                        ['W = сумма рангов A − 12·13/2', '={P1}{R2}-12*13/2', '']], code=None)], sec='np')

# ---- N2: Wilcoxon signed-rank ----
n5 = 14; b5 = rng.integers(3, 10, n5); a5 = np.clip(b5 - rng.integers(-1, 5, n5), 0, 10)
w5 = SS.wilcoxon(a5, b5)
d5 = (a5 - b5).astype(float); d5n = d5[d5 != 0]; rk5 = SS.rankdata(abs(d5n)); V5 = rk5[d5n > 0].sum()
sheet('N2 Уилкоксон парный', 'доп.', 'Знаковый ранговый тест Уилкоксона: балл поражений кожи до и после обработки',
      'wilcox.test(skin$after, skin$before, paired = TRUE)', 'одна свинья (два осмотра)',
      [('pig', 'P', 'номер свиньи — связывает «до» и «после»', '0', None), ('before', 'Y', 'балл поражений до (0–10)', '0', None), ('after', 'Y', 'балл после (0–10)', '0', None), ('diff', 'H', 'after − before', '0', '=C{r}-B{r}')],
      [[i + 1, int(b5[i]), int(a5[i])] for i in range(n5)],
      f'V = {F2(V5,1)} (сумма рангов положительных разниц after − before), p ≈ {F2(w5.pvalue,4)}; нулевые разницы R отбрасывает',
      ['Формат как у парного t-теста. Берут для баллов (порядковая шкала) или сильно скошенных разниц.'],
      extra=[dict(title='Сводка разниц', head=['', 'значение'], fmt='0.0',
                  rows=[['медиана разниц', '=MEDIAN($D$8:$D$21)'], ['уменьшилось (diff < 0)', '=COUNTIF($D$8:$D$21,"<0")'], ['не изменилось', '=COUNTIF($D$8:$D$21,0)'], ['увеличилось', '=COUNTIF($D$8:$D$21,">0")']], code=None)], sec='np')

# ---- N3: Kruskal-Wallis ----
floor = np.repeat(['concrete', 'slatted', 'straw'], 15)
sc = np.concatenate([rng.choice([0, 1, 2, 3, 4], 15, p=[.1, .2, .3, .25, .15]), rng.choice([0, 1, 2, 3, 4], 15, p=[.2, .3, .25, .15, .1]), rng.choice([0, 1, 2, 3, 4], 15, p=[.45, .3, .15, .07, .03])])
kw = SS.kruskal(sc[:15], sc[15:30], sc[30:])
rk3 = '=RANK(C{r},$C$8:$C$52,1)+(COUNTIF($C$8:$C$52,C{r})-1)/2'
sheet('N3 Краскел-Уоллис', 'доп.', 'Краскел–Уоллис: балл хромоты (0–4) на трёх типах пола',
      'kruskal.test(score ~ floor, data = barn)', 'одна свинья',
      [('pig', 'ID', 'номер свиньи', '0', None), ('floor', 'X', 'пол: concrete / slatted / straw', '@', None), ('score', 'Y', 'балл хромоты 0–4 (порядковый)', '0', None), ('rank', 'H', 'ранг среди всех 45', '0.0', rk3)],
      [[i + 1, floor[i], int(sc[i])] for i in range(45)],
      f'χ²(KW) = {F2(kw.statistic,3)}, df = 2, p = {F2(kw.pvalue,4)}',
      ['Формат как у lm(y ~ группа) / ANOVA. Непараметрический аналог однофакторного ANOVA: Y — балл, а не измерение.', 'Если значим — попарно: pairwise.wilcox.test(barn$score, barn$floor).'],
      extra=[dict(title='Медианы и средние ранги', head=['', 'медиана', 'средний ранг'], fmt='0.0',
                  rows=[['concrete', '=MEDIAN($C$8:$C$22)', '=AVERAGE($D$8:$D$22)'], ['slatted', '=MEDIAN($C$23:$C$37)', '=AVERAGE($D$23:$D$37)'], ['straw', '=MEDIAN($C$38:$C$52)', '=AVERAGE($D$38:$D$52)']], code=None)], sec='np')

# ---- N4: Spearman ----
n7 = 30; bcs = rng.choice([1, 2, 3, 4, 5], n7, p=[.1, .2, .35, .25, .1]); weaned = np.clip(np.round(8 + 0.8 * bcs + rng.normal(0, 1.4, n7)), 5, 15).astype(int)
sp = SS.spearmanr(bcs, weaned)
rkx = '=RANK(B{r},$B$8:$B$37,1)+(COUNTIF($B$8:$B$37,B{r})-1)/2'; rky = '=RANK(C{r},$C$8:$C$37,1)+(COUNTIF($C$8:$C$37,C{r})-1)/2'
sheet('N4 Спирмен', 'доп.', 'Корреляция Спирмена: упитанность свиноматки (балл 1–5) и число отнятых поросят',
      'cor.test(sows$bcs, sows$weaned, method = "spearman")', 'одна свиноматка',
      [('sow', 'ID', 'номер свиноматки', '0', None), ('bcs', 'X', 'балл упитанности 1–5 (порядковый)', '0', None), ('weaned', 'Y', 'отнято поросят', '0', None),
       ('rank_bcs', 'H', 'ранг bcs', '0.0', rkx), ('rank_weaned', 'H', 'ранг weaned', '0.0', rky)],
      [[i + 1, int(bcs[i]), int(weaned[i])] for i in range(n7)],
      f'rho = {F2(sp.statistic,3)}, p = {F2(sp.pvalue,4)} (R при связях предупредит, что точный p не посчитать)',
      ['Два столбца-числа (или балла). Для корреляции роли симметричны; X/Y отмечены только по смыслу.', 'Спирмен = обычная корреляция Пирсона, посчитанная по рангам (проверь справа).'],
      extra=[dict(title='Спирмен через ранги', head=['', 'значение'], fmt='0.000',
                  rows=[['Пирсон по рангам = rho', '=CORREL($D$8:$D$37,$E$8:$E$37)'], ['Пирсон по самим числам', '=CORREL($B$8:$B$37,$C$8:$C$37)']], code=None)], sec='np')

INFO2 = {
 'A1 lm X-группа': ('lm, X — группа (= ANOVA)', 'adg', 'число (г/сут)', 'diet — 3 уровня'),
 'A2 lm два фактора': ('lm, две группы (= 2-ф. ANOVA)', 'adg', 'число', 'diet, sex'),
 'T1 t-тест 2 группы': ('t.test, независимые', 'adg', 'число', 'diet — 2 группы'),
 'T2 t-тест парный': ('t.test(paired = TRUE)', 'before, after', 'число, 2 измерения на животное', '— (пара: pig)'),
 'T3 t-тест 1 выборка': ('t.test(mu = …)', 'ph', 'число', '— (сравнение с нормой)'),
 'C1 χ² независимость': ('chisq.test(table)', 'diarrhoea', 'категория', 'vacc — категория'),
 'C2 χ² согласие': ('chisq.test(p = …)', 'colour', 'категория', '— (сравнение с теорией)'),
 'C3 Фишер': ('fisher.test', 'cured', 'категория, мало данных', 'treat'),
 'C4 Мак-Немар': ('mcnemar.test', 'elisa, pcr', 'категория, парная', '— (пара: pig)'),
 'N1 Манн-Уитни': ('wilcox.test, 2 группы', 'days', 'скошенное число', 'treat — 2 группы'),
 'N2 Уилкоксон парный': ('wilcox.test(paired = TRUE)', 'before, after', 'балл, 2 на животное', '— (пара: pig)'),
 'N3 Краскел-Уоллис': ('kruskal.test', 'score', 'балл 0–4', 'floor — 3 группы'),
 'N4 Спирмен': ('cor.test(method = "spearman")', 'weaned', 'число / балл', 'bcs — балл'),
}
ORDER = ['1 lm', 'A1 lm X-группа', 'A2 lm два фактора', '4.3 log(Y)', '4.4 log(X)', '4.5 log-log', '5.3 повторы X', '11 множественная', '13 группы ANCOVA', '15 квадратичная',
         '8 логист 0-1', '8.7 логист фактор', '9.2 k из N', '9.3 Пуассон', '9.6 Пуассон фактор', '9.7 offset', '9.8 передисперсия',
         'T1 t-тест 2 группы', 'T2 t-тест парный', 'T3 t-тест 1 выборка', 'C1 χ² независимость', 'C2 χ² согласие', 'C3 Фишер', 'C4 Мак-Немар',
         'N1 Манн-Уитни', 'N2 Уилкоксон парный', 'N3 Краскел-Уоллис', 'N4 Спирмен']
byname = {s['name']: s for s in SHEETS}; assert set(ORDER) == set(byname), set(byname) ^ set(ORDER)
SHEETS[:] = [byname[k] for k in ORDER]
# ---------- write workbook ----------
FONT = 'Arial'
FILL = {'Y': 'F8CBAD', 'X': 'BDD7EE', 'ID': 'D9D9D9', 'N': 'C6E0B4', 'H': 'E4DFEC', 'P': 'FFE699'}
ROLE = {'Y': 'Y — зависимая (что предсказываем)', 'X': 'X — независимая (чем предсказываем)', 'ID': 'ID — номер, в модель не идёт',
        'N': 'N / объём — нужен модели, но не X', 'P': 'ID пары — нужен тесту: связывает два измерения одного животного', 'H': 'служебный (формула) — R делает сам, в данные не нужен'}
thin = Side(style='thin', color='BFBFBF'); BOX = Border(left=thin, right=thin, top=thin, bottom=thin)
f = lambda **k: Font(name=FONT, **k)
wb = Workbook(); ov = wb.active; ov.title = 'Обзор'

for S_ in SHEETS:
    ws = wb.create_sheet(S_['name']); cols = S_['cols']; nc = len(cols)
    ws['A1'] = S_['title']; ws['A1'].font = f(bold=True, size=13)
    ws['A2'] = 'Код R:'; ws['A2'].font = f(bold=True)
    ws['B2'] = S_['code']; ws['B2'].font = Font(name='Courier New', size=10); ws['B2'].alignment = Alignment(wrap_text=True, vertical='top')
    ws.merge_cells(start_row=2, start_column=2, end_row=2, end_column=max(nc, 6))
    ws.row_dimensions[2].height = 15 * (S_['code'].count('\n') + 1) + 4
    ws['A3'] = f'Одна строка = {S_["row_is"]}.  Наблюдений: {len(S_["rows"])}.'; ws['A3'].font = f(italic=True)
    ws['A5'] = None
    for j, (nm, role, desc, fmt, frm) in enumerate(cols, start=1):
        c = ws.cell(row=5, column=j, value={'Y': 'Y', 'X': 'X', 'ID': 'ID', 'N': 'N', 'H': 'служебный', 'P': 'ID пары'}[role])
        c.font = f(bold=True, size=9); c.fill = PatternFill('solid', fgColor=FILL[role]); c.alignment = Alignment(horizontal='center'); c.border = BOX
        c = ws.cell(row=6, column=j, value=nm); c.font = f(bold=True); c.fill = PatternFill('solid', fgColor=FILL[role]); c.alignment = Alignment(horizontal='center'); c.border = BOX
        c.comment = Comment(ROLE[role], 'Claude')
        c = ws.cell(row=7, column=j, value=desc); c.font = f(size=9, italic=True); c.alignment = Alignment(wrap_text=True, vertical='top'); c.border = BOX
        c.fill = PatternFill('solid', fgColor=FILL[role])
        ws.column_dimensions[get_column_letter(j)].width = 16 if role != 'H' else 18
    ws.row_dimensions[7].height = 40
    for i, row in enumerate(S_['rows']):
        r = 8 + i
        for j, (nm, role, desc, fmt, frm) in enumerate(cols, start=1):
            v = frm.format(r=r) if frm else row[j - 1]
            c = ws.cell(row=r, column=j, value=v); c.number_format = fmt; c.font = f(color='7F7F7F' if role == 'H' else '000000')
            c.alignment = Alignment(horizontal='center')
    ws.freeze_panes = 'A8'
    # notes panel
    nc0 = nc + 2; L = get_column_letter(nc0)
    ws.column_dimensions[L].width = 70
    def note(r, text, bold=False, fill=None):
        c = ws.cell(row=r, column=nc0, value=text); c.font = f(bold=bold, size=10); c.alignment = Alignment(wrap_text=True, vertical='top')
        if fill: c.fill = PatternFill('solid', fgColor=fill)
    note(5, 'Как устроены данные', True, 'FFF2CC')
    rr = 6
    for t in S_['notes']:
        note(rr, '• ' + t); rr += 1
    note(rr + 1, 'Что покажет R на этих данных', True, 'FFF2CC'); note(rr + 2, S_['fitted']); rr += 4
    note(rr, f'Урок: {S_["day"]}', False)
    r0 = rr + 2; nrows = len(S_['rows']); prevR = []
    PL = {f'P{j}': get_column_letter(nc0 + j) for j in range(8)}
    for ex in S_['extra']:
        ws.cell(row=r0, column=nc0, value=ex['title']).font = f(bold=True)
        for j, hname in enumerate(ex['head']):
            cc = ws.cell(row=r0 + 1, column=nc0 + j, value=hname); cc.font = f(bold=True, size=10); cc.border = BOX; cc.fill = PatternFill('solid', fgColor='EDEDED')
        Rs = [r0 + 2 + i for i in range(len(ex['rows']))]
        ctx = dict(PL, N1=8, NL=7 + nrows, **{f'R{i}': v for i, v in enumerate(Rs)}, **{f'Q{i}': v for i, v in enumerate(prevR)})
        for i, rw in enumerate(ex['rows']):
            for j, v in enumerate(rw):
                if isinstance(v, str) and v.startswith('='): v = v.format(**ctx)
                cc = ws.cell(row=Rs[i], column=nc0 + j, value=v); cc.border = BOX
                cc.font = f(size=10, bold=(j == 0)); cc.number_format = ex.get('fmt', '0.00') if j > 0 else 'General'
                if j == 0: cc.alignment = Alignment(wrap_text=True)
        nxt = Rs[-1] + 1
        if ex.get('code'):
            ws.cell(row=nxt, column=nc0, value='R: ' + ex['code']).font = Font(name='Courier New', size=10); nxt += 1
        ex['_rows'] = Rs; ex['_c0'] = nc0
        prevR = Rs; r0 = nxt + 1
    for j in range(1, 5): ws.column_dimensions[get_column_letter(nc0 + j)].width = max(ws.column_dimensions[get_column_letter(nc0 + j)].width or 0, 13)

INFO = {
 '1 lm': ('lm', 'w70 — масса в 70 дней', 'число (кг)', 'wean — масса при отъёме'),
 '4.3 log(Y)': ('lm, log у Y', 'titre — титр', 'число, растёт «в разы»', 'week'),
 '4.4 log(X)': ('lm, log у X', 'liveborn', 'число', 'premix (дозы удвоением)'),
 '4.5 log-log': ('lm, log у обоих', 'feed — корм, кг/сут', 'число', 'bw — масса'),
 '5.3 повторы X': ('lm и lack-of-fit', 'infect — % поражения', 'число', 'light (5 уровней, по 15 повторов)'),
 '8 логист 0-1': ('glm binomial', 'died', '0 / 1', 'wean'),
 '8.7 логист фактор': ('glm binomial', 'died', '0 / 1', 'vacc — группа no / yes'),
 '9.2 k из N': ('glm binomial, cbind', 'dead из placed', 'k из N (два столбца)', 'hours'),
 '9.3 Пуассон': ('glm poisson', 'stillborn', 'счёт 0, 1, 2…', 'parity'),
 '9.6 Пуассон фактор': ('glm poisson', 'bites', 'счёт', 'enrich — группа из 3'),
 '9.7 offset': ('glm poisson + offset', 'cases', 'счёт; объём pigs', 'zinc — группа no / yes'),
 '9.8 передисперсия': ('poisson → quasipoisson / NB', 'bites', 'счёт с большим разбросом', 'space'),
 '11 множественная': ('lm, несколько X', 'wean', 'число (кг)', 'age, litter'),
 '13 группы ANCOVA': ('lm, число + группа', 'adg — привес', 'число (г/сут)', 'start (число), diet (группа)'),
 '15 квадратичная': ('lm, кривая', 'adg', 'число', 'temp (и temp² в формуле)'),
}
# ---------- overview ----------
INFO.update(INFO2)
ov['A1'] = 'Как выглядят «сырые» данные: регрессии, t-тесты, категориальные данные, непараметрические методы'; ov['A1'].font = f(bold=True, size=14)
ov['A2'] = 'Каждый лист — одна таблица в том виде, в каком её загружают в R (read.csv / read_excel). Цвет шапки показывает роль столбца.'; ov['A2'].font = f(italic=True)
legend = [('Y', 'Y — зависимая переменная: то, что предсказываем / измеряем как исход; СЛЕВА от ~ в формуле R'),
          ('X', 'X — независимая переменная (или группа): то, чем объясняем; СПРАВА от ~'),
          ('N', 'N / объём: число испытаний для «k из N» или объём для offset — модели нужен, но это не X'),
          ('P', 'ID пары — в парных тестах обязателен: связывает два измерения одного животного'),
          ('ID', 'ID — номер наблюдения, в модель не идёт'),
          ('H', 'Служебный столбец-формула: показывает, что R делает сам (log, x², 0/1, ранги, разницы). В файл для R его не кладут')]
LBL = {'Y': 'Y', 'X': 'X', 'N': 'N', 'P': 'ID пары', 'ID': 'ID', 'H': 'служебный'}
for i, (k, t) in enumerate(legend):
    c = ov.cell(row=4 + i, column=1, value=LBL[k]); c.fill = PatternFill('solid', fgColor=FILL[k]); c.font = f(bold=True); c.border = BOX; c.alignment = Alignment(horizontal='center')
    ov.cell(row=4 + i, column=2, value=t).font = f()
hdr = ['Лист', 'День', 'Метод', 'Y (зависимая)', 'Какой Y', 'X (независимые)', 'Одна строка =', 'n', 'Код R']
SECT = {'lm': 'Линейная регрессия (lm): Y — число', 'glm': 'Обобщённые модели (glm): Y — 0/1, «k из N» или счёт',
        't': 't-тесты: сравнение средних', 'cat': 'Категориальные данные: Y — категория', 'np': 'Непараметрические методы: ранги вместо чисел'}
R0 = 12
for j, hname in enumerate(hdr, start=1):
    c = ov.cell(row=R0, column=j, value=hname); c.font = f(bold=True, color='FFFFFF'); c.fill = PatternFill('solid', fgColor='404040'); c.border = BOX
    c.alignment = Alignment(wrap_text=True, vertical='center')
r = R0; cur = None
for S_ in SHEETS:
    if S_['sec'] != cur:
        cur = S_['sec']; r += 1
        c = ov.cell(row=r, column=1, value=SECT[cur]); c.font = f(bold=True, size=11); c.fill = PatternFill('solid', fgColor='F2F2F2')
        ov.merge_cells(start_row=r, start_column=1, end_row=r, end_column=9)
    r += 1; m, yv, ytype, xv = INFO[S_['name']]
    lines = [l for l in S_['code'].split('\n') if not l.startswith('pens$diet <- factor')]
    vals = [S_['name'], S_['day'], m, yv, ytype, xv, S_['row_is'], f"=COUNTA('{S_['name']}'!A8:A2000)", lines[0]]
    for j, v in enumerate(vals, start=1):
        c = ov.cell(row=r, column=j, value=v); c.font = f(size=10); c.border = BOX; c.alignment = Alignment(wrap_text=True, vertical='top')
        if j == 4: c.fill = PatternFill('solid', fgColor=FILL['Y'])
        if j == 6: c.fill = PatternFill('solid', fgColor=FILL['X'])
        if j == 9: c.font = Font(name='Courier New', size=9)
    ov.cell(row=r, column=1).hyperlink = f"#'{S_['name']}'!A1"; ov.cell(row=r, column=1).font = f(size=10, color='0563C1', underline='single')
for j, w_ in enumerate([22, 11, 26, 22, 24, 24, 26, 6, 62], start=1):
    ov.column_dimensions[get_column_letter(j)].width = w_

# method chooser
r += 3
ov.cell(row=r, column=1, value='Какой метод выбрать: смотри на Y и на X').font = f(bold=True, size=12); r += 1
CH = ['Y (исход)', 'X', 'Параметрический метод', 'Если Y — балл, скошен, выбросы', 'Лист']
for j, hname in enumerate(CH, start=1):
    c = ov.cell(row=r, column=j, value=hname); c.font = f(bold=True, color='FFFFFF'); c.fill = PatternFill('solid', fgColor='404040'); c.border = BOX; c.alignment = Alignment(wrap_text=True)
CHOOSE = [
 ('число', 'нет (сравнить с нормой)', 't.test(y, mu = …)', 'wilcox.test(y, mu = …)', 'T3'),
 ('число', 'группа из 2, независимые', 't.test(y ~ g) = lm(y ~ g)', 'wilcox.test(y ~ g) (Манн–Уитни)', 'T1, N1'),
 ('число, 2 измерения на животное', 'пара (до / после)', 't.test(after, before, paired = TRUE)', 'wilcox.test(…, paired = TRUE)', 'T2, N2'),
 ('число', 'группа из 3+', 'lm(y ~ g) + anova = однофакторный ANOVA', 'kruskal.test(y ~ g)', 'A1, N3'),
 ('число', 'две группы-фактора', 'lm(y ~ g1 + g2) или g1 * g2', '—', 'A2'),
 ('число', 'число', 'lm(y ~ x); кор. Пирсона cor.test', 'кор. Спирмена cor.test(method = "spearman")', '1 lm, N4'),
 ('число', 'несколько X / число + группа', 'lm(y ~ x1 + x2 + g)', '—', '11, 13'),
 ('0 / 1', 'любые X', 'glm(…, family = binomial)', '—', '8, 8.7'),
 ('k из N', 'любые X', 'glm(cbind(k, N − k) ~ …, binomial)', '—', '9.2'),
 ('счёт 0, 1, 2…', 'любые X', 'glm(…, family = poisson); передисперсия → quasipoisson / glm.nb', '—', '9.3–9.8'),
 ('категория', 'категория', 'chisq.test(table(x, y)); мало данных → fisher.test', '(сам по себе непараметрический)', 'C1, C3'),
 ('категория', 'нет (сравнить с теорией)', 'chisq.test(table(y), p = …)', '', 'C2'),
 ('категория, 2 на животное', 'пара', 'mcnemar.test(table(m1, m2))', '', 'C4'),
]
for row in CHOOSE:
    r += 1
    for j, v in enumerate(row, start=1):
        c = ov.cell(row=r, column=j, value=v); c.font = f(size=10) if j not in (3, 4) else Font(name='Courier New', size=9); c.border = BOX; c.alignment = Alignment(wrap_text=True, vertical='top')
        if j == 1: c.fill = PatternFill('solid', fgColor=FILL['Y'])
        if j == 2: c.fill = PatternFill('solid', fgColor=FILL['X'])

rules = r + 3
ov.cell(row=rules, column=1, value='Общие правила «сырых» данных').font = f(bold=True, size=12)
RULES = [
 'Одна строка = одно наблюдение (поросёнок, свиноматка, станок, машина). Один столбец = одна переменная. Первая строка — короткие имена без пробелов (их пишешь в формуле R).',
 'Y хранится КАК ЕСТЬ: титр, корм, число укусов. Логарифмы, квадраты, 0/1 для групп и ранги пишутся в формуле R или считаются тестом, а не хранятся в данных.',
 'Группа (рацион, вакцина, тип пола) — ОДИН текстовый столбец. R сам превращает его в столбцы 0/1; опорный уровень — первый по алфавиту, если не задать factor(…, levels = …).',
 'Независимые группы — «длинный» формат (столбец группы + столбец Y). Парные данные — «широкий» (одна строка = животное, два столбца измерений) или длинный, но тогда обязателен ID пары.',
 'Категориальные данные храни по одной строке на животное; таблицу сопряжённости делает table(). Готовую таблицу 2×2 тоже можно ввести в R: matrix(c(62, 79, 38, 21), nrow = 2).',
 'Если счёт собран с разного «объёма» (поросят в станке, минут наблюдения) — нужен отдельный столбец объёма для offset(log(объём)). Готовую частоту в Пуассон не подают.',
 'Нули в счётах и 0 в 0/1 — нормальные данные. Не удаляй их и не прибавляй «+1».',
 'Данные на листах 9.3, 9.6, 9.7, 9.8, счёты на 8.7 и средние/SD на A1 — те же, что в уроке. Остальные листы смоделированы в том же формате; что покажет R, написано справа на каждом листе.',
]
for i, t in enumerate(RULES):
    c = ov.cell(row=rules + 1 + i, column=1, value=f'{i+1}. {t}'); c.font = f(size=10); c.alignment = Alignment(wrap_text=True, vertical='top')
    ov.merge_cells(start_row=rules + 1 + i, start_column=1, end_row=rules + 1 + i, end_column=9); ov.row_dimensions[rules + 1 + i].height = 30
ov.freeze_panes = 'A13'
XLSX = '../primery-dannyh.xlsx'
wb.save(XLSX); print('saved', len(SHEETS))


# ================= recalc formulas, export datadata.json for the app =================
def recalc(path):
    """values of Excel formulas: the xlsx skill's recalc.py if XLSX_RECALC is set, else LibreOffice headless round-trip"""
    rc = os.environ.get('XLSX_RECALC')
    if rc:
        subprocess.run([sys.executable, rc, path, '120'], check=True, capture_output=True); return path
    soff = os.environ.get('SOFFICE') or shutil.which('soffice') or shutil.which('libreoffice')
    if not soff: raise SystemExit('нужен LibreOffice (soffice) или XLSX_RECALC=путь к recalc.py')
    td = tempfile.mkdtemp(); subprocess.run([soff, '--headless', '--convert-to', 'xlsx', '--outdir', td, path], check=True, capture_output=True)
    return os.path.join(td, os.path.basename(path))
from openpyxl import load_workbook
WV = load_workbook(recalc(XLSX), data_only=True)
DEC = {'0': 0, '0.0': 1, '0.00': 2, '0.000': 3, '0.0000': 4, '@': None, 'General': None}
def fmtv(v, dec, comma=False):
    if v is None: return ''
    if isinstance(v, str): return v
    if dec is None: dec = 0 if float(v).is_integer() else 4
    s = f'{float(v):.{dec}f}'
    return s.replace('.', ',').replace('-', '−') if comma else s
def clean(t):
    t = t.replace('точно как в уроке: ', '').replace(' — машины из урока 9.2', '')
    t = re.sub(r' \(данные урока [^)]*\)', '', t)
    for a, b in (('Ниже в этой колонке — ', 'Ниже — '), ('Столбцы dietACID/dietPRO справа показывают', 'Столбцы dietACID/dietPRO в таблице показывают'), (' (13.1)', ''),
                 ('(справа — то же формулами)', '(ниже — она же)'), ('(проверь справа)', '(проверь ниже)')):
        t = t.replace(a, b)
    t = re.sub(r' \(в уроке [^)]*\)', '', t)
    return t
import re
SECN = {'lm': 'Линейная регрессия (lm)', 'glm': 'glm: 0/1, k из N, счёт', 't': 't-тесты', 'cat': 'Категориальные данные', 'np': 'Непараметрические'}
YTYPE = {k: INFO[k][2] for k in INFO}; METH = {k: INFO[k][0] for k in INFO}
ROLE_TXT = {'Y': 'Y — зависимая', 'X': 'X — независимая', 'ID': 'номер, в модель не идёт', 'N': 'N / объём', 'P': 'ID пары', 'H': 'служебный, R делает сам'}

# ---- questions ----
import random
RND = random.Random(5101)
def mc(q, opts, ex):
    """opts: list of (text, correct). Shuffle deterministically, keep one correct."""
    o = opts[:]; RND.shuffle(o)
    return dict(t='mc', q=q, o=[x[0] for x in o], a=[i for i, x in enumerate(o) if x[1]][0], ex=ex)
def code(s): return '<code>' + s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;') + '</code>'
def wrong_codes(S_, Y, X, right):
    m = re.search(r'data = (\w+)', right); D = m.group(1) if m else 'd'; a = f', data = {D}'
    t = [f'lm({Y} ~ {X}{a})', f'glm({Y} ~ {X}, family = binomial{a})', f'glm({Y} ~ {X}, family = poisson{a})', f't.test({Y} ~ {X}{a})',
         f'chisq.test(table({D}${X}, {D}${Y}))', f'wilcox.test({Y} ~ {X}{a})', f'lm(log({Y}) ~ {X}{a})', f'kruskal.test({Y} ~ {X}{a})', f'cor.test({D}${X}, {D}${Y})']
    RND.shuffle(t); out = []
    key = lambda c: c.split('(')[0] + ('binomial' in c) * 'b' + ('poisson' in c) * 'p' + ('log(' in c) * 'L'
    rk = key(right)
    for c in t:
        if key(c) != rk and key(c) not in [key(x) for x in out]: out.append(c)
        if len(out) == 3: break
    return out
SPECIAL_Q2 = {
 '1 lm': ('lm(w70 ~ wean, data = piglets)', ['lm(wean ~ w70, data = piglets)', 'glm(w70 ~ wean, family = binomial, data = piglets)', 't.test(w70 ~ wean, data = piglets)'],
          'Y — масса в 70 дней (число), X — масса при отъёме (число) → lm(w70 ~ wean). Поменять местами нельзя: lm(wean ~ w70) — другая прямая. t-тест — для двух групп, а не числового X.'),
 '9.3 Пуассон': ('glm(stillborn ~ parity, family = poisson, data = sows)', ['lm(log(stillborn) ~ parity, data = sows)', 'glm(stillborn ~ parity, family = binomial, data = sows)', 'lm(stillborn ~ log(parity), data = sows)'],
                 'Y — счёт 0, 1, 2… → Пуассон. log(stillborn) не существует при нулях; binomial — для 0/1 или «k из N».'),
 '9.6 Пуассон фактор': ('glm(bites ~ enrich, family = poisson, data = pens)', ['glm(bites ~ enrich, family = binomial, data = pens)', 'lm(log(bites) ~ enrich, data = pens)', 'chisq.test(table(pens$enrich, pens$bites))'],
                        'Счёт укусов + группа → Пуассон с фактором. (Ранговый kruskal.test тоже возможен, но он не даёт rate ratio.)'),
 'N1 Манн-Уитни': ('wilcox.test(days ~ treat, data = sick)', ['t.test(days ~ treat, data = sick, paired = TRUE)', 'chisq.test(table(sick$treat, sick$days))', 'wilcox.test(sick$days, mu = 0)'],
                   'Две независимые группы, Y скошен (один поросёнок болел 21 день) → ранговый тест для двух групп. Данные не парные; χ² — для категорий.'),
 'N4 Спирмен': ('cor.test(sows$bcs, sows$weaned, method = "spearman")', ['chisq.test(table(sows$bcs, sows$weaned))', 't.test(sows$bcs, sows$weaned, paired = TRUE)', 'glm(weaned ~ bcs, family = binomial, data = sows)'],
                'bcs — балл (порядковая шкала), вопрос «связаны ли» → ранговая корреляция Спирмена. Парный t-тест сравнивает средние двух измерений одной величины, а это разные величины.'),
 'T1 t-тест 2 группы': ('t.test(adg ~ diet, data = pens, var.equal = TRUE)', ['t.test(pens$adg, mu = 0)', 'chisq.test(table(pens$diet, pens$adg))', 'lm(diet ~ adg, data = pens)'],
                        'Число (привес) в двух независимых группах → t-тест; то же даст lm(adg ~ diet). Слева от ~ всегда Y.'),
 'C1 χ² независимость': ('chisq.test(table(farm$vacc, farm$diarrhoea))', ['mcnemar.test(table(farm$vacc, farm$diarrhoea))', 't.test(diarrhoea ~ vacc, data = farm)', 'chisq.test(table(farm$diarrhoea), p = c(0.5, 0.5))'],
                        'Две категории у разных поросят → таблица 2 × 2 и χ² на независимость. Мак-Немар — для парных данных, t-тест — для чисел, а χ² с p — для сравнения одной категории с теорией.'),
 'C3 Фишер': ('fisher.test(table(trial$treat, trial$cured))', ['chisq.test(table(trial$treat, trial$cured))', 'mcnemar.test(table(trial$treat, trial$cured))', 't.test(cured ~ treat, data = trial)'],
             'Таблица 2 × 2, но ожидаемые частоты меньше 5 (20 поросят) → точный тест Фишера. χ² здесь неточен; Мак-Немар — для парных данных.'),
 'T2 t-тест парный': ('t.test(cort$after, cort$before, paired = TRUE)', ['t.test(cort$after, cort$before)', 'lm(after ~ before, data = cort)', 'wilcox.test(cort$after, cort$before)'],
                      'Одни и те же свиньи измерены дважды — нужен парный тест. Без paired = TRUE R посчитает тест для двух независимых групп.'),
 'T3 t-тест 1 выборка': ('t.test(carc$ph, mu = 5.6)', ['t.test(carc$ph)', 'chisq.test(carc$ph, p = 5.6)', 'lm(ph ~ carcass, data = carc)'],
                        'Одна выборка сравнивается с числом-нормой: mu = 5.6. Без mu R проверит «среднее = 0».'),
 'C2 χ² согласие': ('chisq.test(table(f2$colour), p = c(0.25, 0.75))', ['chisq.test(table(f2$colour))', 'chisq.test(table(f2$colour), p = c(0.75, 0.25))', 't.test(f2$colour)'],
                   'Ожидаемые доли берутся из теории (3 : 1). Порядок p — как у уровней table(): по алфавиту coloured, white → c(0.25, 0.75). Без p R проверит равные доли.'),
 'C4 Мак-Немар': ('mcnemar.test(table(test$elisa, test$pcr))', ['chisq.test(table(test$elisa, test$pcr))', 'fisher.test(table(test$elisa, test$pcr))', 't.test(test$elisa, test$pcr, paired = TRUE)'],
                 'Оба результата получены на одной свинье — данные парные. χ² и Фишер считают строки независимыми; Мак-Немар смотрит на несогласные пары.'),
 'N2 Уилкоксон парный': ('wilcox.test(skin$after, skin$before, paired = TRUE)', ['wilcox.test(skin$after, skin$before)', 't.test(skin$after, skin$before)', 'kruskal.test(list(skin$after, skin$before))'],
                        'Баллы одних и тех же свиней до и после — парный ранговый тест (знаковый ранговый Уилкоксона).'),
 '9.7 offset': ('glm(cases ~ zinc + offset(log(pigs)), family = poisson, data = pens)', ['glm(cases ~ zinc, family = poisson, data = pens)', 'glm(cases ~ zinc + pigs, family = poisson, data = pens)', 'lm(cases / pigs ~ zinc, data = pens)'],
                'Счёт с разным объёмом (поросят в станке): pigs идёт как offset(log(pigs)) — с коэффициентом 1, а не как X.'),
 '9.2 k из N': ('glm(cbind(dead, placed - dead) ~ hours, family = binomial, data = trucks)', ['glm(dead ~ hours, family = binomial, data = trucks)', 'lm(dead / placed ~ hours, data = trucks)', 'glm(dead ~ hours, family = poisson, data = trucks)'],
                '«k из N»: в cbind пишут успехи и неуспехи (dead и placed − dead). Просто dead с binomial — ошибка: R ждёт 0/1.'),
 '9.8 передисперсия': ('glm(bites ~ space, family = quasipoisson, data = pens)', ['lm(log(bites) ~ space, data = pens)', 'glm(bites ~ space, family = binomial, data = pens)', 'lm(bites ~ space, data = pens)'],
                       'Счёт, у Пуассона deviance / df = 2,91 → передисперсия → quasipoisson (или MASS::glm.nb). Логарифм счётов с нулями не берут.'),
 '4.3 log(Y)': ('lm(log(titre) ~ week, data = vacc)', ['lm(titre ~ log(week), data = vacc)', 'glm(titre ~ week, family = poisson, data = vacc)', 'lm(ln_titre ~ week, data = vacc)'],
               'Титр растёт и падает «в разы» → log у Y, и пишут его в формуле: log(titre). Столбца ln_titre в данных для R нет.'),
 '4.4 log(X)': ('lm(liveborn ~ log(premix), data = sows)', ['lm(log(liveborn) ~ premix, data = sows)', 'lm(liveborn ~ premix, data = sows)', 'lm(log(liveborn) ~ log(premix), data = sows)'],
               'Дозы идут удвоением, эффект затухает → log у X. Y (живорождённые) остаётся как есть.'),
 '4.5 log-log': ('lm(log(feed) ~ log(bw), data = pigs)', ['lm(feed ~ log(bw), data = pigs)', 'lm(log(feed) ~ bw, data = pigs)', 'lm(feed ~ bw, data = pigs)'],
                'Вопрос «во сколько раз Y, если X вдвое больше» → log и у Y, и у X.'),
 '15 квадратичная': ('lm(adg ~ temp + I(temp^2), data = rooms)', ['lm(adg ~ temp + temp^2, data = rooms)', 'lm(adg ~ temp2, data = rooms)', 'lm(log(adg) ~ temp, data = rooms)'],
                    'Квадрат пишут как I(temp^2). Без I() R поймёт temp^2 как «взаимодействие temp с собой» = просто temp.'),
 '11 множественная': ('lm(wean ~ age + litter, data = litters)', ['lm(wean ~ age, data = litters)', 'lm(wean ~ age * litter_id, data = litters)', 'lm(age + litter ~ wean, data = litters)'],
                     'Два X через +. Номер гнезда (litter_id) в модель не идёт; Y один — слева.'),
 '13 группы ANCOVA': ('lm(adg ~ start + diet, data = pens)', ['lm(adg ~ start + dietACID, data = pens)', 'lm(adg ~ diet, data = pens)', 't.test(adg ~ diet, data = pens)'],
                     'Число (start) + группа (diet) в одной модели. Группу пишут одним словом diet — столбцы 0/1 R делает сам.'),
 'A2 lm два фактора': ('lm(adg ~ diet + sex, data = pigs)', ['t.test(adg ~ diet + sex, data = pigs)', 'chisq.test(table(pigs$diet, pigs$sex))', 'lm(adg ~ dietPRO + sexgilt, data = pigs)'],
                      'Две группы-фактора одновременно → lm(adg ~ diet + sex) (двухфакторный ANOVA). t-тест умеет только одну группу из двух уровней.'),
 '5.3 повторы X': ('anova(lm(infect ~ light), lm(infect ~ factor(light)))', ['anova(lm(infect ~ light))', 't.test(infect ~ light)', 'chisq.test(table(light, infect))'],
                  'Lack-of-fit: сравнивают прямую (light — число) с моделью средних групп (factor(light)). Возможно, потому что у X есть повторы.'),
}
def make_qs(S_):
    qs = []; cols = [c for c in S_['cols'] if c[1] != 'H']; Ys = [c[0] for c in cols if c[1] == 'Y']; Xs = [c[0] for c in cols if c[1] == 'X']
    nm = S_['name']
    # Q1: roles
    if len(Ys) == 1:
        Y = Ys[0]; ytxt = YTYPE[nm]
        opts = [(code(c[0]) + ' — ' + c[2], c[1] == 'Y') for c in cols]
        qs.append(mc('Какой столбец здесь <b>Y</b> — зависимая переменная (то, что слева от ~)?', opts,
                     f'Y — {code(Y)}: {ytxt}. ' + ('X — ' + ', '.join(code(x) for x in Xs) + '. ' if Xs else 'X нет: сравнение идёт с числом из теории или нормой. ') +
                     ('Номер (' + code(cols[0][0]) + ') в модель не идёт.' if cols[0][1] == 'ID' else '')))
    else:
        a, b = Ys[0], Ys[1]; pid = [c[0] for c in cols if c[1] == 'P'][0]
        qs.append(mc(f'Что такое столбцы {code(a)} и {code(b)}?', [
            (f'Два измерения одного Y у одного и того же животного; {code(pid)} связывает пару', True),
            (f'{code(a)} — X, {code(b)} — Y', False), ('Две независимые группы животных', False), (f'{code(b)} — объём для offset', False)],
            f'Одна строка = одно животное, оба измерения в ней. Поэтому тест парный, а {code(pid)} — ID пары: без него пары не восстановить.'))
    # Q2: code
    first = [l for l in S_['code'].split('\n') if not l.startswith('pens$diet <- factor')][0].split('   #')[0].strip()
    if nm in SPECIAL_Q2:
        right, wr, ex = SPECIAL_Q2[nm]
    else:
        right = re.sub(r'^\w+\s*<-\s*', '', first); Y = Ys[0]; X = Xs[0] if Xs else '1'
        wr = wrong_codes(S_, Y, X, right); ex = f'Y — {YTYPE[nm]}' + (', X — ' + ', '.join(Xs) if Xs else '') + f' → {METH[nm]}.'
    qs.append(mc('Какой код R подходит к этим данным?', [(code(right), True)] + [(code(w), False) for w in wr], ex))
    # Q3: special role
    roles = [c[1] for c in S_['cols']]
    if 'N' in roles:
        c = [c for c in S_['cols'] if c[1] == 'N'][0]
        if nm == '9.2 k из N':
            qs.append(mc(f'Зачем столбец {code(c[0])}?', [('Это N: сколько было «попыток»; вместе с dead даёт «k из N»', True), ('Это ещё один X', False), ('Это номер машины', False), ('Его можно удалить, оставив долю dead / placed', False)],
                         'Биномиальной модели нужны и k, и N: доля 0/20 и 0/250 — разная информация. Поэтому в данных два столбца, а в формуле cbind(dead, placed − dead).'))
        else:
            qs.append(mc(f'Зачем столбец {code(c[0])}?', [('Объём наблюдения: идёт в offset(log(pigs)), чтобы модель была про частоту на поросёнка', True), ('Это X со своим коэффициентом', False), ('Это Y', False), ('Нужен только для подписи', False)],
                         'В станке на 16 поросят случаев больше просто из-за размера. offset(log(pigs)) делает сравнение «на поросёнка»; коэффициента у него нет.'))
    elif any(c[1] == 'X' and c[3] == '@' for c in S_['cols']) and nm not in ('C1 χ² независимость', 'C3 Фишер'):
        c = [c for c in S_['cols'] if c[1] == 'X' and c[3] == '@'][0]
        levels = sorted(set(r[[x[0] for x in S_['cols']].index(c[0])] for r in S_['rows']))
        qs.append(mc(f'{code(c[0])} хранится текстом ({", ".join(levels)}). Что нужно сделать с ним перед анализом?', [
            ('Ничего: R сам сделает столбцы 0/1; опорный уровень — первый по алфавиту (или задать factor(…, levels = …))', True),
            ('Перекодировать в 1, 2, 3 и подать как число', False), ('Самому создать столбцы 0/1 для каждого уровня, включая опорный', False), ('Удалить: текст в анализ не идёт', False)],
            f'Группа — один текстовый столбец. Опорный уровень здесь — {code(levels[0])}' + (' (если не задать иначе через factor)' if nm in ('A1 lm X-группа', '13 группы ANCOVA') else '') + '. Числа 1, 2, 3 сделали бы из групп «прямую».'))
    elif 'H' in roles:
        c = [c for c in S_['cols'] if c[1] == 'H'][0]
        qs.append(mc(f'Нужно ли класть столбец {code(c[0])} в файл, который читает R?', [
            ('Нет: это служебный расчёт, R делает его сам (в формуле или внутри теста)', True), ('Да, без него модель не посчитать', False), ('Да, это и есть Y', False)],
            f'{c[2][0].upper() + c[2][1:]}. В данных хранят исходные значения; преобразования пишут в формуле R.'))
    elif nm in ('C1 χ² независимость', 'C3 Фишер'):
        qs.append(mc('Почему здесь χ², а там — Фишер?' if nm == 'C1 χ² независимость' else 'Почему здесь Фишер, а не χ²?', [
            ('Решает размер ожидаемых частот: все ≥ 5 → χ²; есть < 5 → Фишер', True), ('Фишер — для чисел, χ² — для категорий', False), ('Фишер — для парных данных', False), ('Решает число строк в таблице', False)],
            'Формат данных у обоих одинаковый (два текстовых столбца). Ожидаемые = итог строки × итог столбца / N; в C1 минимальное 29,5, в C3 — 3,5.'))
    return qs

OUTJ = []
for i, S_ in enumerate(SHEETS):
    ws = WV[S_['name']]; nrows = len(S_['rows'])
    cols = [dict(n=c[0], r=c[1], d=c[2], k=DEC.get(c[3])) for c in S_['cols']]
    rows = []
    for r in range(8, 8 + nrows):
        rows.append([fmtv(ws.cell(row=r, column=j + 1).value, cols[j]['k']) for j in range(len(cols))])
    extras = []
    for ex in S_['extra']:
        c0 = ex['_c0']; dec = DEC.get(ex.get('fmt', '0.00'))
        tr = []
        for rI in ex['_rows']:
            row = []
            for j in range(len(ex['head'])):
                v = ws.cell(row=rI, column=c0 + j).value
                row.append(fmtv(v, None if isinstance(v, str) else dec, comma=True) if j else (v or ''))
            tr.append(row)
        extras.append(dict(title=ex['title'], head=ex['head'], rows=tr, code=ex.get('code') or ''))
    OUTJ.append(dict(id=i + 1, name=S_['name'], sec=S_['sec'], title=S_['title'], code=S_['code'], row=S_['row_is'], meth=METH[S_['name']],
                     y=INFO[S_['name']][1], ytype=YTYPE[S_['name']], x=INFO[S_['name']][3], cols=cols, rows=rows,
                     fit=clean(S_['fitted']), notes=[clean(t) for t in S_['notes']], extras=extras, qs=make_qs(S_)))
CHOOSE_J = [list(r) for r in CHOOSE]
open('datadata.json', 'w').write(clean(json.dumps(dict(D=OUTJ, secs=SECN, choose=CHOOSE_J, rules=RULES[:-1]), ensure_ascii=False)))
print('datadata.json:', len(OUTJ), 'наборов,', sum(len(d['qs']) for d in OUTJ), 'вопросов,', os.path.getsize('datadata.json') // 1024, 'KB')
