import streamlit as st
import numpy as np
import plotly.graph_objects as go
from scipy.integrate import odeint


# --- Математическая модель системы ---
def system_model(y, t, Kp, Ki, Kd, setpoint, params):
    """
    Честная модель системы 2-го порядка с полноценным ПИД-регулятором.
    """
    # Теперь у нас ТРИ состояния: положение, скорость и интеграл ошибки
    theta, dtheta, integral_error = y

    T = params['T']
    zeta = params['zeta']
    K = params['K']
    U_max = params['U_max']

    # 1. Текущая ошибка
    error = setpoint - theta

    # 2. Полноценный ПИД-закон управления
    u = Kp * error + Ki * integral_error - Kd * dtheta

    # 3. Физическое ограничение (насыщение)
    u = np.clip(u, -U_max, U_max)

    # 4. Дифференциальные уравнения
    ddtheta = (K * u - 2 * zeta * T * dtheta - theta) / (T ** 2)
    d_integral_error = error  # Скорость изменения интеграла - это сама ошибка

    return [dtheta, ddtheta, d_integral_error]


def simulate(Kp, Ki, Kd, setpoint, sim_time, params):
    t = np.linspace(0, sim_time, 500)
    # Добавляем третий ноль - начальное значение для интеграла ошибки
    y0 = [0, 0, 0]
    solution = odeint(system_model, y0, t, args=(Kp, Ki, Kd, setpoint, params))
    return t, solution[:, 0]


# --- Алгоритм оптимизации (PSO) ---
def pso_optimization(setpoint, sim_time, params, n_particles=15, iterations=20):
    bounds = np.array([(0, 50), (0, 20), (0, 20)])

    particles = np.random.uniform(0, 20, (n_particles, 3))
    velocities = np.zeros((n_particles, 3))

    p_best = particles.copy()
    p_best_scores = np.full(n_particles, np.inf)

    g_best = particles[0]
    g_best_score = np.inf

    progress_bar = st.progress(0)

    for i in range(iterations):
        for j in range(n_particles):
            # ВАЖНОЕ ИСПРАВЛЕНИЕ: Теперь передаем Ki (particles[j, 1]) в симуляцию
            _, response = simulate(particles[j, 0], particles[j, 1], particles[j, 2], setpoint, sim_time, params)
            score = np.sum(np.abs(setpoint - response))

            if score < p_best_scores[j]:
                p_best_scores[j] = score
                p_best[j] = particles[j].copy()

            if score < g_best_score:
                g_best_score = score
                g_best = particles[j].copy()

        # Обновление скоростей и позиций
        r1, r2 = np.random.rand(), np.random.rand()
        velocities = 0.5 * velocities + 1.5 * r1 * (p_best - particles) + 1.5 * r2 * (g_best - particles)
        particles += velocities
        particles = np.clip(particles, bounds[:, 0], bounds[:, 1])

        progress_bar.progress((i + 1) / iterations)

    return g_best


# --- Интерфейс Streamlit ---
st.set_page_config(page_title="Идентификация ПИД (PSO)", layout="wide")
st.title("🤖 Настройка ПИД-регулятора нелинейной системы")
st.markdown("Построение моделей идентификации поисковыми методами")

# Боковая панель с параметрами объекта
st.sidebar.header("⚙️ Параметры системы")
system_params = {
    'T': st.sidebar.slider("Постоянная времени (T)", 0.1, 5.0, 1.0),
    'zeta': st.sidebar.slider("Демпфирование (zeta)", 0.05, 1.0, 0.2),
    'K': st.sidebar.slider("Усиление объекта (K)", 0.5, 5.0, 1.0),
    'U_max': st.sidebar.slider("Насыщение (U_max)", 1, 100, 10)
}
sim_time = st.sidebar.number_input("Время симуляции (сек)", 5, 50, 20)
setpoint = st.sidebar.number_input("Уставка (Setpoint)", 0.0, 50.0, 10.0)
# --- НОВЫЙ БЛОК НАСТРОЕК PSO ---
st.sidebar.markdown("---") # Разделительная линия
st.sidebar.header("Настройки алгоритма PSO")
pso_particles = st.sidebar.slider("Количество частиц", 10, 100, 25) # По умолчанию 25
pso_iterations = st.sidebar.slider("Количество итераций", 10, 100, 30) # По умолчанию 30
tab1, tab2 = st.tabs(["Ручная настройка", "Оптимизация PSO"])

with tab1:
    col1, col2 = st.columns([1, 3])
    with col1:
        st.subheader("Коэффициенты")
        m_kp = st.slider("Пропорциональный (Kp)", 0.0, 50.0, 1.0, key="m_kp")
        m_ki = st.slider("Интегральный (Ki)", 0.0, 20.0, 0.0, key="m_ki")
        m_kd = st.slider("Дифференциальный (Kd)", 0.0, 20.0, 0.1, key="m_kd")

        # --- НОВОЕ: Вычисление и вывод IAE для ручного режима ---
        t, res = simulate(m_kp, m_ki, m_kd, setpoint, sim_time, system_params)
        iae_manual = np.sum(np.abs(setpoint - res))
        st.markdown("---")
        st.metric(label="Ошибка (IAE)", value=f"{iae_manual:.2f}", delta="Ручной режим", delta_color="off")

    with col2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t, y=res, name="Выход системы", line=dict(color='firebrick', width=3)))
        fig.add_trace(go.Scatter(x=t, y=[setpoint] * len(t), name="Уставка", line=dict(dash='dash', color='gray')))
        fig.update_layout(title="Переходный процесс (Ручной режим)", xaxis_title="Время (с)", yaxis_title="Значение")
        st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Автоматический подбор параметров")
    if st.button("Запустить алгоритм роя частиц (PSO)"):
        # Если добавил ползунки настроек PSO, используй их тут. Если нет, оставь как было.
        best_params = pso_optimization(setpoint, sim_time, system_params)
        kp_opt, ki_opt, kd_opt = best_params

        t_opt, res_opt = simulate(kp_opt, ki_opt, kd_opt, setpoint, sim_time, system_params)

        # --- НОВОЕ: Вычисление IAE для оптимального режима ---
        iae_opt = np.sum(np.abs(setpoint - res_opt))

        # Красивый вывод результатов в три колонки
        st.success("Оптимизация успешно завершена!")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Kp", f"{kp_opt:.2f}")
        c2.metric("Ki", f"{ki_opt:.2f}")
        c3.metric("Kd", f"{kd_opt:.2f}")
        c4.metric("Минимальная IAE", f"{iae_opt:.2f}", delta="- Максимальная точность")

        fig_opt = go.Figure()
        fig_opt.add_trace(go.Scatter(x=t_opt, y=res_opt, name="PSO Результат", line=dict(color='royalblue', width=3)))
        fig_opt.add_trace(
            go.Scatter(x=t_opt, y=[setpoint] * len(t_opt), name="Уставка", line=dict(dash='dash', color='gray')))
        fig_opt.update_layout(title="Оптимизированный переходный процесс", xaxis_title="Время (с)",
                              yaxis_title="Значение")
        st.plotly_chart(fig_opt, use_container_width=True)
    else:
        st.info("Нажмите кнопку, чтобы запустить поиск минимума функции ошибки.")