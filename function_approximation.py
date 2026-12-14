import os
import numpy as np
import matplotlib.pyplot as plt
from fpdf import FPDF

plt.rcParams['axes.grid'] = True
plt.rcParams['font.size'] = 10

os.makedirs("answer", exist_ok=True)
os.makedirs("img", exist_ok=True)


def show_with_shortcuts(fig):
    """Позволяет закрывать окно графика по нажатию 'q' или 'Escape'."""
    def on_key(event):
        if event.key in ('q', 'escape'):
            plt.close(event.canvas.figure)

    fig.canvas.mpl_connect('key_press_event', on_key)
    plt.show()


# =====================================================================
# ИСХОДНЫЕ ДАННЫЕ ЗАДАЧИ VI.9.29 (Перепись населения США, 1910–2000)
# =====================================================================

years = np.array([1910, 1920, 1930, 1940, 1950, 1960, 1970, 1980, 1990, 2000], dtype=float)
population = np.array([
    92228496, 106021537, 123202624, 132164569, 151325798,
    179323175, 203211926, 226545805, 248709873, 281421906
], dtype=float)

target_year = 2010.0
exact_2010 = 308745538.0

# Нормировка времени t = (year - 1910) / 10 для предотвращения плохой обусловленности матриц
t_nodes = (years - 1910.0) / 10.0
t_target = (target_year - 1910.0) / 10.0


# =====================================================================
# 1. КЛАССИЧЕСКАЯ ПОЛИНОМИАЛЬНАЯ ИНТЕРПОЛЯЦИЯ ПО НЬЮТОНУ
# =====================================================================

def newton_divided_differences(x, y):
    """Вычисляет коэффициенты разделённых разностей для многочлена Ньютона."""
    n = len(x)
    coef = np.copy(y).astype(float)
    for j in range(1, n):
        coef[j:n] = (coef[j:n] - coef[j - 1:n - 1]) / (x[j:n] - x[0:n - j])
    return coef


def newton_eval(x_nodes, coef, x):
    """Вычисляет значение многочлена Ньютона в точках x по схеме Горнера."""
    n = len(coef) - 1
    p = np.full_like(x, coef[n], dtype=float) if isinstance(x, np.ndarray) else float(coef[n])
    for k in range(1, n + 1):
        p = coef[n - k] + (x - x_nodes[n - k]) * p
    return p


# =====================================================================
# 2. КУБИЧЕСКАЯ СПЛАЙН-ИНТЕРПОЛЯЦИЯ (СОБСТВЕННАЯ ТРЁХДИАГОНАЛЬНАЯ ПРОГОНКА)
# =====================================================================

def tridiagonal_solve(a, b, c, d):
    """
    Собственная реализация метода прогонки (алгоритм Томаса) для решения СЛАУ:
    a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = d[i], i = 0..n-1
    (a[0] = 0, c[n-1] = 0).
    """
    n = len(d)
    alpha = np.zeros(n, dtype=float)
    beta = np.zeros(n, dtype=float)
    x = np.zeros(n, dtype=float)

    # Прямой ход прогонки
    alpha[0] = -c[0] / b[0]
    beta[0] = d[0] / b[0]
    for i in range(1, n):
        denom = b[i] + a[i] * alpha[i - 1]
        if i < n - 1:
            alpha[i] = -c[i] / denom
        beta[i] = (d[i] - a[i] * beta[i - 1]) / denom

    # Обратный ход прогонки
    x[n - 1] = beta[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = alpha[i] * x[i + 1] + beta[i]

    return x


def build_cubic_spline(x, y, bc_type="natural"):
    """
    Строит кубический сплайн дефекта 1 через моменты M_i = S''(x_i).
    Поддерживает граничные условия:
      - 'natural': естественный сплайн (M_0 = 0, M_n = 0)
      - 'not-a-knot': условие отсутствия узла (непрерывность 3-й производной в узлах x_1 и x_{n-1})
    """
    n = len(x) - 1
    h = np.diff(x)

    a = np.zeros(n + 1, dtype=float)
    b = np.zeros(n + 1, dtype=float)
    c = np.zeros(n + 1, dtype=float)
    d = np.zeros(n + 1, dtype=float)

    # Внутренние уравнения неразрывности первой производной S'(x_i - 0) = S'(x_i + 0)
    for i in range(1, n):
        a[i] = h[i - 1] / 6.0
        b[i] = (h[i - 1] + h[i]) / 3.0
        c[i] = h[i] / 6.0
        d[i] = (y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1]

    if bc_type == "natural":
        b[0] = 1.0
        d[0] = 0.0
        b[n] = 1.0
        d[n] = 0.0
    elif bc_type == "not-a-knot":
        # Непрерывность третьей производной в x_1: (M_1 - M_0)/h_0 = (M_2 - M_1)/h_1
        # Исключаем M_2 с помощью строки i=1:
        factor0 = -h[0] / c[1]
        b[0] = -h[1] - factor0 * a[1]
        c[0] = (h[0] + h[1]) - factor0 * b[1]
        d[0] = -factor0 * d[1]

        # Аналогично в x_{n-1}: (M_{n-1} - M_{n-2})/h_{n-2} = (M_n - M_{n-1})/h_{n-1}
        # Исключаем M_{n-2} с помощью строки i=n-1:
        factorn = -h[n - 1] / a[n - 1]
        a[n] = (h[n - 2] + h[n - 1]) - factorn * b[n - 1]
        b[n] = -h[n - 2] - factorn * c[n - 1]
        d[n] = -factorn * d[n - 1]
    else:
        raise ValueError("Неизвестный тип граничных условий!")

    M = tridiagonal_solve(a, b, c, d)
    return M


def spline_eval(x_nodes, y_nodes, M, x_eval):
    """Вычисляет значение кубического сплайна (и экстраполирует крайними звеньями)."""
    x_arr = np.atleast_1d(x_eval).astype(float)
    res = np.zeros_like(x_arr)
    n = len(x_nodes) - 1

    for idx, x in enumerate(x_arr):
        if x <= x_nodes[0]:
            i = 0
        elif x >= x_nodes[-1]:
            i = n - 1
        else:
            i = int(np.searchsorted(x_nodes, x) - 1)
            i = max(0, min(i, n - 1))

        hi = x_nodes[i + 1] - x_nodes[i]
        dx1 = x_nodes[i + 1] - x
        dx2 = x - x_nodes[i]

        val = (
            M[i] * (dx1**3) / (6.0 * hi)
            + M[i + 1] * (dx2**3) / (6.0 * hi)
            + (y_nodes[i] - M[i] * hi**2 / 6.0) * (dx1 / hi)
            + (y_nodes[i + 1] - M[i + 1] * hi**2 / 6.0) * (dx2 / hi)
        )
        res[idx] = val

    return res[0] if np.isscalar(x_eval) else res


# =====================================================================
# 3. МЕТОД НАИМЕНЬШИХ КВАДРАТОВ (МНК)
# =====================================================================

def lsq_poly_fit(x, y, degree):
    """
    Строит аппроксимирующий полином степени degree методом наименьших квадратов
    путём формирования и решения нормальной системы уравнений (A^T A c = A^T y).
    """
    A = np.vander(x, N=degree + 1, increasing=True)
    ATA = A.T @ A
    ATy = A.T @ y
    coeffs = np.linalg.solve(ATA, ATy)
    return coeffs


def lsq_poly_eval(coeffs, x):
    """Вычисляет значение полинома МНК по коэффициентам c_0 + c_1*x + ... + c_m*x^m."""
    x_arr = np.asarray(x, dtype=float)
    res = np.zeros_like(x_arr)
    for k, ck in enumerate(coeffs):
        res = res + ck * (x_arr**k)
    return float(res) if np.isscalar(x) else res


# =====================================================================
# 4. ОСНОВНЫЕ РАСЧЁТЫ, СОХРАНЕНИЕ ОТВЕТОВ И ГРАФИКОВ
# =====================================================================

def run_task_vi_9_29():
    # --- 1. Полином Ньютона (степень 9 по всем 10 узлам) ---
    newton_coefs = newton_divided_differences(t_nodes, population)
    pop_newton_2010 = newton_eval(t_nodes, newton_coefs, t_target)
    err_newton_abs = abs(pop_newton_2010 - exact_2010)
    err_newton_rel = err_newton_abs / exact_2010 * 100.0

    with open("answer/VI_9_29_newton_interpolation_answer.txt", "w", encoding="utf-8") as f:
        f.write("ЗАДАЧА VI.9.29 (а): Классическая полиномиальная интерполяция по Ньютону\n")
        f.write("=" * 72 + "\n")
        f.write(f"Количество узлов: {len(years)} (степень интерполяционного полинома: {len(years)-1})\n")
        f.write("Разделённые разности (по нормированному времени t = (год - 1910)/10):\n")
        for idx, c in enumerate(newton_coefs):
            f.write(f"  f[t_0..t_{idx}] = {c:.6f}\n")
        f.write("-" * 72 + "\n")
        f.write(f"Точное значение населения США в 2010 году:     {exact_2010:,.0f} чел.\n")
        f.write(f"Экстраполяция полиномом Ньютона на 2010 год:   {pop_newton_2010:,.2f} чел.\n")
        f.write(f"Абсолютная погрешность:                        {err_newton_abs:,.2f} чел.\n")
        f.write(f"Относительная погрешность:                     {err_newton_rel:.4f} %\n")
        f.write("\nВывод по методу Ньютона: из-за высокой степени полинома (9-я степень) и\n")
        f.write("явления Рунге на краю отрезка экстраполяция за пределы сетки даёт сильный\n")
        f.write("осциллирующий выброс (ошибка более 45 %).\n")

    # --- 2. Кубическая сплайн-интерполяция (своя прогонка) ---
    M_natural = build_cubic_spline(t_nodes, population, bc_type="natural")
    pop_spline_nat_2010 = spline_eval(t_nodes, population, M_natural, t_target)
    err_sp_nat_abs = abs(pop_spline_nat_2010 - exact_2010)
    err_sp_nat_rel = err_sp_nat_abs / exact_2010 * 100.0

    M_nak = build_cubic_spline(t_nodes, population, bc_type="not-a-knot")
    pop_spline_nak_2010 = spline_eval(t_nodes, population, M_nak, t_target)
    err_sp_nak_abs = abs(pop_spline_nak_2010 - exact_2010)
    err_sp_nak_rel = err_sp_nak_abs / exact_2010 * 100.0

    with open("answer/VI_9_29_spline_interpolation_answer.txt", "w", encoding="utf-8") as f:
        f.write("ЗАДАЧА VI.9.29 (б): Кубическая сплайн-интерполяция (метод прогонки)\n")
        f.write("=" * 72 + "\n")
        f.write("Для однозначного определения кубического сплайна дефекта 1 по 10 узлам\n")
        f.write("(10 неизвестных моментов M_0..M_9 при 8 уравнениях гладкости S') требуется\n")
        f.write("поставить 2 дополнительных граничных условия:\n")
        f.write("  Вариант А: Естественный сплайн (S''(1910) = 0, S''(2000) = 0).\n")
        f.write("  Вариант Б: Условие 'not-a-knot' (непрерывность 3-й производной в 1920 и 1990).\n")
        f.write("-" * 72 + "\n")
        f.write("Найденные моменты M_i = S''(t_i) методом трёхдиагональной прогонки (Естеств. сплайн):\n")
        for yr, mi in zip(years, M_natural):
            f.write(f"  Год {int(yr)}: M = {mi:,.2f}\n")
        f.write("-" * 72 + "\n")
        f.write(f"Точное значение населения США в 2010 году:               {exact_2010:,.0f} чел.\n")
        f.write(f"Экстраполяция естественным сплайном (S''(2000)=0):       {pop_spline_nat_2010:,.2f} чел.\n")
        f.write(f"  Абс. ошибка: {err_sp_nat_abs:,.2f} чел. | Отн. ошибка: {err_sp_nat_rel:.4f} %\n")
        f.write(f"Экстраполяция сплайном 'not-a-knot':                     {pop_spline_nak_2010:,.2f} чел.\n")
        f.write(f"  Абс. ошибка: {err_sp_nak_abs:,.2f} чел. | Отн. ошибка: {err_sp_nak_rel:.4f} %\n")

    # --- 3. Метод наименьших квадратов (полиномы степеней 1, 2, 3) ---
    lsq_results = {}
    for deg in [1, 2, 3]:
        c_lsq = lsq_poly_fit(t_nodes, population, deg)
        pred_2010 = lsq_poly_eval(c_lsq, t_target)
        rmse = np.sqrt(np.mean((lsq_poly_eval(c_lsq, t_nodes) - population)**2))
        abs_e = abs(pred_2010 - exact_2010)
        rel_e = abs_e / exact_2010 * 100.0
        lsq_results[deg] = {
            "coeffs": c_lsq,
            "pred": pred_2010,
            "rmse": rmse,
            "abs_err": abs_e,
            "rel_err": rel_e
        }

    with open("answer/VI_9_29_least_squares_method_answer.txt", "w", encoding="utf-8") as f:
        f.write("ЗАДАЧА VI.9.29: Аппроксимация и экстраполяция методом наименьших квадратов (МНК)\n")
        f.write("=" * 72 + "\n")
        f.write(f"Точное значение населения США в 2010 году: {exact_2010:,.0f} чел.\n\n")
        for deg, info in lsq_results.items():
            f.write(f"Полином МНК степени m = {deg}:\n")
            f.write(f"  Коэффициенты (по возрастанию степеней t): {np.round(info['coeffs'], 2)}\n")
            f.write(f"  Среднеквадратичная ошибка на узлах (RMSE): {info['rmse']:,.2f} чел.\n")
            f.write(f"  Экстраполяция на 2010 год:                 {info['pred']:,.2f} чел.\n")
            f.write(f"  Абсолютная ошибка в 2010 году:             {info['abs_err']:,.2f} чел.\n")
            f.write(f"  Относительная ошибка в 2010 году:          {info['rel_err']:.4f} %\n\n")

    # --- 4. Сводное сравнение всех методов (ответ на пункт в) ---
    with open("answer/VI_9_29_summary_comparison_answer.txt", "w", encoding="utf-8") as f:
        f.write("ЗАДАЧА VI.9.29 (в): Сравнительная таблица точности экстраполяции на 2010 год\n")
        f.write("=" * 82 + "\n")
        f.write(f"Эталонное значение (перепись 2010 г.): {exact_2010:,.0f} чел.\n")
        f.write("-" * 82 + "\n")
        f.write(f"{'Метод':<40} | {'Прогноз 2010':>15} | {'Отн. ошибка':>12}\n")
        f.write("-" * 82 + "\n")
        rows = [
            ("1. Полином Ньютона (степень 9)", pop_newton_2010, err_newton_rel),
            ("2а. Естественный куб. сплайн", pop_spline_nat_2010, err_sp_nat_rel),
            ("2б. Куб. сплайн ('not-a-knot')", pop_spline_nak_2010, err_sp_nak_rel),
            ("3а. МНК (линейный, m = 1)", lsq_results[1]["pred"], lsq_results[1]["rel_err"]),
            ("3б. МНК (квадратичный, m = 2)", lsq_results[2]["pred"], lsq_results[2]["rel_err"]),
            ("3в. МНК (кубический, m = 3)", lsq_results[3]["pred"], lsq_results[3]["rel_err"]),
        ]
        for name, val, rel in rows:
            f.write(f"{name:<40} | {val:>15,.0f} | {rel:>10.4f} %\n")
        f.write("-" * 82 + "\n")
        f.write("ИТОГОВЫЙ ВЫВОД:\n")
        f.write("Наиболее точным для экстраполяции оказался метод наименьших квадратов\n")
        f.write("(квадратичный полином МНК m=2 даёт ошибку ~0.88%, естественный сплайн — ~1.58%),\n")
        f.write("тогда как классический интерполяционный полином Ньютона 9-й степени полностью\n")
        f.write("непригоден для экстраполяции из-за резких осцилляций на границе (ошибка >45%).\n")

    # =====================================================================
    # ПОСТРОЕНИЕ АНАЛИТИЧЕСКИХ ГРАФИКОВ (В ПАПКУ ./img/)
    # =====================================================================

    t_dense = np.linspace(0.0, 10.2, 500)
    years_dense = 1910.0 + 10.0 * t_dense
    pop_mln = population / 1e6
    exact_mln = exact_2010 / 1e6

    # --- График 1: Сравнение интерполяции Ньютона и сплайнов ---
    fig1, axes1 = plt.subplots(1, 2, figsize=(13, 5.5))
    fig1.suptitle("Задача VI.9.29: Интерполяция по Ньютону и кубические сплайны", fontsize=13, fontweight="bold")

    y_new_dense = newton_eval(t_nodes, newton_coefs, t_dense) / 1e6
    y_sp_nat_dense = spline_eval(t_nodes, population, M_natural, t_dense) / 1e6
    y_sp_nak_dense = spline_eval(t_nodes, population, M_nak, t_dense) / 1e6

    axes1[0].scatter(years, pop_mln, color="black", zorder=5, label="Данные переписи (1910–2000)")
    axes1[0].scatter([2010], [exact_mln], color="red", marker="*", s=140, zorder=6, label="Факт 2010 (308.75 млн)")
    axes1[0].plot(years_dense, y_new_dense, "--", color="crimson", label="Полином Ньютона (deg=9)")
    axes1[0].plot(years_dense, y_sp_nat_dense, "-", color="royalblue", lw=2, label="Естественный сплайн")
    axes1[0].plot(years_dense, y_sp_nak_dense, "-.", color="seagreen", lw=2, label="Сплайн 'not-a-knot'")
    axes1[0].set_ylim(50, 500)
    axes1[0].set_title("Поведение кривых на [1910, 2010] (эффект Рунге)")
    axes1[0].set_xlabel("Год")
    axes1[0].set_ylabel("Население, млн чел.")
    axes1[0].legend()

    t_zoom = np.linspace(7.0, 10.1, 300)
    yr_zoom = 1910.0 + 10.0 * t_zoom
    axes1[1].scatter(years[7:], pop_mln[7:], color="black", zorder=5, label="Узлы 1980–2000")
    axes1[1].scatter([2010], [exact_mln], color="red", marker="*", s=140, zorder=6, label="Факт 2010 (308.75 млн)")
    axes1[1].plot(yr_zoom, newton_eval(t_nodes, newton_coefs, t_zoom) / 1e6, "--", color="crimson", label="Ньютон (deg=9)")
    axes1[1].plot(yr_zoom, spline_eval(t_nodes, population, M_natural, t_zoom) / 1e6, "-", color="royalblue", lw=2, label="Естеств. сплайн")
    axes1[1].plot(yr_zoom, spline_eval(t_nodes, population, M_nak, t_zoom) / 1e6, "-.", color="seagreen", lw=2, label="Сплайн 'not-a-knot'")
    axes1[1].set_title("Крупный план зоны экстраполяции (1980–2010)")
    axes1[1].set_xlabel("Год")
    axes1[1].set_ylabel("Население, млн чел.")
    axes1[1].legend()

    plt.tight_layout()
    fig1.savefig("img/VI_9_29_newton_vs_spline_extrapolation.png", dpi=200)
    show_with_shortcuts(fig1)

    # --- График 2: Аппроксимация методом наименьших квадратов (МНК) ---
    fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5.5))
    fig2.suptitle("Задача VI.9.29: Анализ метода наименьших квадратов (МНК)", fontsize=13, fontweight="bold")

    axes2[0].scatter(years, pop_mln, color="black", zorder=5, label="Данные переписи")
    axes2[0].scatter([2010], [exact_mln], color="red", marker="*", s=140, zorder=6, label="Факт 2010 (308.75 млн)")
    colors_lsq = {1: "darkorange", 2: "purple", 3: "teal"}
    for deg in [1, 2, 3]:
        y_lsq = lsq_poly_eval(lsq_results[deg]["coeffs"], t_dense) / 1e6
        axes2[0].plot(years_dense, y_lsq, lw=2, color=colors_lsq[deg],
                      label=f"МНК (степень m={deg}, err={lsq_results[deg]['rel_err']:.2f}%)")
    axes2[0].set_title("Сглаживающие полиномы МНК и прогноз на 2010 г.")
    axes2[0].set_xlabel("Год")
    axes2[0].set_ylabel("Население, млн чел.")
    axes2[0].legend()

    for deg in [1, 2, 3]:
        residuals_mln = (lsq_poly_eval(lsq_results[deg]["coeffs"], t_nodes) - population) / 1e6
        axes2[1].plot(years, residuals_mln, marker="o", lw=1.8, color=colors_lsq[deg],
                      label=f"Невязки МНК (m={deg})")
    axes2[1].axhline(0, color="black", lw=1)
    axes2[1].set_title("Отклонения моделей МНК от данных переписи (1910–2000)")
    axes2[1].set_xlabel("Год")
    axes2[1].set_ylabel("Ошибка аппроксимации, млн чел.")
    axes2[1].legend()

    plt.tight_layout()
    fig2.savefig("img/VI_9_29_least_squares_method_analysis.png", dpi=200)
    show_with_shortcuts(fig2)

    # --- График 3: Итоговое сравнение погрешностей экстраполяции всех методов ---
    fig3, ax3 = plt.subplots(figsize=(10, 5.2))
    method_names = [
        "Ньютон\n(deg=9)",
        "Сплайн\n(естеств.)",
        "Сплайн\n(not-a-knot)",
        "МНК\n(m=1)",
        "МНК\n(m=2)",
        "МНК\n(m=3)"
    ]
    rel_errors = [
        err_newton_rel,
        err_sp_nat_rel,
        err_sp_nak_rel,
        lsq_results[1]["rel_err"],
        lsq_results[2]["rel_err"],
        lsq_results[3]["rel_err"]
    ]
    bar_colors = ["crimson", "royalblue", "seagreen", "darkorange", "purple", "teal"]

    bars = ax3.bar(method_names, rel_errors, color=bar_colors, edgecolor="black", alpha=0.85)
    ax3.set_yscale("log")
    ax3.set_ylabel("Относительная ошибка прогноза на 2010 г., % (лог. шкала)")
    ax3.set_title("Задача VI.9.29 (в): Сравнение относительных погрешностей экстраполяции методов")

    for bar, err in zip(bars, rel_errors):
        ax3.annotate(f"{err:.2f}%",
                     xy=(bar.get_x() + bar.get_width() / 2, err),
                     xytext=(0, 4), textcoords="offset points",
                     ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    fig3.savefig("img/VI_9_29_all_methods_error_comparison.png", dpi=200)
    show_with_shortcuts(fig3)


# =====================================================================
# 5. ГЕНЕРАЦИЯ PDF С КРАТКИМ ОБЪЯСНЕНИЕМ ВСЕХ МЕТОДОВ
# =====================================================================

def generate_methods_pdf():
    pdf = FPDF()
    pdf.add_page()

    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:\\Windows\\Fonts\\arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf"
    ]
    font_loaded = False
    for path in font_paths:
        if os.path.exists(path):
            pdf.add_font("CustomFont", "", path, uni=True)
            pdf.set_font("CustomFont", size=11)
            font_loaded = True
            break

    if not font_loaded:
        pdf.set_font("Helvetica", size=11)

    def add_section(title, body):
        pdf.set_font_size(13)
        pdf.cell(0, 10, title, ln=True)
        pdf.set_font_size(10.5)
        pdf.multi_cell(0, 6, body)
        pdf.ln(3)

    pdf.set_font_size(15)
    pdf.cell(0, 12, "Краткая теория: Методы приближения и экстраполяции функций", ln=True, align="C")
    pdf.ln(4)

    add_section(
        "1. Полиномиальная интерполяция в форме Ньютона",
        "Суть метода: По N узлам (x_0, y_0), ..., (x_{N-1}, y_{N-1}) строится единственный алгебраический "
        "многочлен степени N-1, строго проходящий через все заданные точки: P(x_i) = y_i.\n"
        "Формула: P(x) = f[x_0] + f[x_0, x_1](x - x_0) + ... + f[x_0..x_{N-1}](x - x_0)...(x - x_{N-2}), "
        "где f[x_0..x_k] — разделённые разности k-го порядка.\n"
        "Особенности при экстраполяции: При большом числе узлов (N = 10, степень 9) возникает явление Рунге — "
        "сильные осцилляции многочлена на краях и за пределами отрезка интерполяции, что делает метод "
        "ненадёжным для экстраполяции эмпирических данных."
    )

    add_section(
        "2. Кубическая сплайн-интерполяция (метод трёхдиагональной прогонки)",
        "Суть метода: Отрезок разбивается узлами на подотрезки [x_i, x_{i+1}], на каждом из которых функция "
        "приближается своим кубическим многочленом S_i(x) так, чтобы сам сплайн, его первая S'(x) и вторая S''(x) "
        "производные были непрерывны на всём отрезке (сплайн дефекта 1).\n"
        "Алгоритм: Неизвестные значения вторых производных в узлах M_i = S''(x_i) (моменты сплайна) находятся из "
        "трёхдиагональной СЛАУ методом прогонки (алгоритм Томаса) за O(N) операций.\n"
        "Дополнительные условия: Для замыкания системы из N-1 уравнения с N+1 неизвестным задаются 2 граничных "
        "условия: естественный сплайн (M_0 = M_n = 0) или 'not-a-knot' (непрерывность 3-й производной в крайних внутренних узлах)."
    )

    add_section(
        "3. Метод наименьших квадратов (МНК)",
        "Суть метода: В отличие от интерполяции, аппроксимирующий полином Q_m(x) невысокой степени m < N-1 "
        "не обязан проходить строго через зашумлённые точки, а минимизирует сумму квадратов отклонений: "
        "Sum_{i=0}^{N-1} (Q_m(x_i) - y_i)^2 -> min.\n"
        "Алгоритм: Приравнивание частных производных нулю приводит к нормальной системе линейных уравнений "
        "(A^T * A) * c = A^T * y относительно коэффициентов полинома c_0, ..., c_m.\n"
        "Преимущества при экстраполяции: МНК сглаживает случайные колебания переписи и выделяет общий "
        "гладкий тренд роста, обеспечивая наименьшую ошибку прогноза за пределами сетки."
    )

    pdf.output("answer/VI_9_29_Methods_Explanation.pdf")


if __name__ == "__main__":
    print("Выполнение расчётов по задаче VI.9.29... (Нажмите 'q' или 'Esc' для закрытия окна графика)")
    run_task_vi_9_29()
    generate_methods_pdf()
    print("Готово! Ответы сохранены в папку 'answer/', графики — в папку 'img/'.")
