# Модель: Математичне моделювання біологічного росту бактерій (5 семестр)
# Автор: Бордіян Микола Павлович, група AI-231

from flask import Flask, request, jsonify
import numpy as np
from scipy.integrate import odeint
import sys

# Ініціалізація Flask-додатку
app = Flask(__name__)

# Ваш оригінальний клас моделі (графіки прибрано для оптимізації роботи API)
class BacteriaGrowthModel:
    def __init__(self, mu_max=0.5, Ks=0.01, Y=0.4):
        self.mu_max = mu_max
        self.Ks = Ks
        self.Y = Y

    def _equations(self, variables, t):
        N, S = variables
        if S < 0: S = 0
        mu = self.mu_max * (S / (self.Ks + S))
        dNdt = mu * N
        dSdt = -(1 / self.Y) * dNdt
        return [dNdt, dSdt]

    def solve(self, N0, S0, t_max, steps=1000):
        try:
            self.t = np.linspace(0, t_max, steps)
            y0 = [N0, S0]
            solution = odeint(self._equations, y0, self.t)
            self.N = solution[:, 0]
            self.S = solution[:, 1]
            return self.t, self.N, self.S
        except Exception as e:
            print(f"Помилка при обчисленні: {e}")
            sys.exit(1)

    def calculate_metrics(self):
        max_n = np.max(self.N)
        td = np.log(2) / self.mu_max
        idx_stat = np.where(self.S < 0.01 * np.max(self.S))[0]
        t_stat = self.t[idx_stat[0]] if len(idx_stat) > 0 else None
        return max_n, td, t_stat

# Створення Endpoint'у /calculate
@app.route('/calculate', methods=['GET', 'POST'])
def calculate():
    # Отримання параметрів залежно від типу запиту (JSON або URL)
    if request.method == 'POST':
        data = request.get_json() or {}
        N0 = float(data.get('N0', 0.05))
        S0 = float(data.get('S0', 2.0))
        t_max = float(data.get('t_max', 30.0))
    else: # GET
        N0 = float(request.args.get('N0', 0.05))
        S0 = float(request.args.get('S0', 2.0))
        t_max = float(request.args.get('t_max', 30.0))

    # Виконання обчислень
    model = BacteriaGrowthModel()
    model.solve(N0=N0, S0=S0, t_max=t_max)
    max_n, td, t_stat = model.calculate_metrics()

    # Формування JSON-відповіді
    return jsonify({
        "input": {"N0": N0, "S0": S0, "t_max": t_max},
        "result": {
            "max_biomass_g_l": round(max_n, 4),
            "doubling_time_hours": round(td, 4),
            "stationary_phase_start_hours": round(t_stat, 4) if t_stat else None
        }
    })

if __name__ == '__main__':
    # Запуск сервера на порту 5000
    app.run(host='0.0.0.0', port=5000)
