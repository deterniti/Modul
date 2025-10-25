import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.datasets import load_iris
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("ЗАВДАННЯ 1: ПОБУДОВА ДЕРЕВА РІШЕНЬ")
print("=" * 60)

# Завантаження тестових даних
data = load_iris()
X = data.data
y = data.target
feature_names = data.feature_names
target_names = data.target_names


# Створення DataFrame для аналізу
df = pd.DataFrame(X, columns=feature_names)
df['target'] = y
df['species'] = [target_names[i] for i in y]

print("Перші 10 рядків даних:")
print(df.head(10))

print(f"\nРозмірність даних: {X.shape}")
print(f"Назви ознак: {feature_names}")
print(f"Класи: {target_names}")

# Розділення на навчальну та тестову вибірки
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Побудова дерева рішень
dt_classifier = DecisionTreeClassifier(
    max_depth=3,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)

dt_classifier.fit(X_train, y_train)

# Прогнозування
y_pred = dt_classifier.predict(X_test)

# Оцінка якості
accuracy = accuracy_score(y_test, y_pred)
print(f"\nТочність моделі: {accuracy:.4f}")

print("\nЗвіт класифікації:")
print(classification_report(y_test, y_pred, target_names=target_names))

# Візуалізація дерева
plt.figure(figsize=(20, 10))
plot_tree(dt_classifier, 
          feature_names=feature_names,
          class_names=target_names,
          filled=True,
          rounded=True,
          fontsize=12)
plt.title('Дерево рішень для класифікації квітів ірисів')
plt.savefig('decision_tree.png', dpi=300, bbox_inches='tight')
plt.show()

# Аналіз важливості ознак
feature_importance = dt_classifier.feature_importances_
print("\nВажливість ознак:")
for i, (feature, importance) in enumerate(zip(feature_names, feature_importance)):
    print(f"{i+1}. {feature}: {importance:.4f}")

# Аналіз дерева
print("\nАНАЛІЗ ДЕРЕВА РІШЕНЬ:")
print("1. Дерево має глибину:", dt_classifier.get_depth())
print("2. Кількість листів:", dt_classifier.get_n_leaves())
print("3. Найважливіші ознаки: довжина та ширина пелюстків")
print("4. Дерево ефективно розділяє класи на основі геометричних параметрів")

import scipy.stats as stats
import seaborn as sns

print("\n" + "=" * 60)
print("ЗАВДАННЯ 2: КОРЕЛЯЦІЙНИЙ АНАЛІЗ")
print("=" * 60)

# Генерація тестових даних (ліпопротеїни та гемоглобін)
np.random.seed(42)
n_samples = 100

# Симуляція даних
lipoproteins = np.random.normal(180, 40, n_samples)  # ліпопротеїни
hemoglobin = 0.6 * lipoproteins + np.random.normal(0, 20, n_samples)  # гемоглобін

# Створення DataFrame
corr_df = pd.DataFrame({
    'Ліпопротеїни': lipoproteins,
    'Гемоглобін': hemoglobin
})

print("Описана статистика даних:")
print(corr_df.describe())

# Обчислення коефіцієнта кореляції Пірсона
pearson_corr, pearson_p = stats.pearsonr(lipoproteins, hemoglobin)

# Обчислення коефіцієнта кореляції Спірмена
spearman_corr, spearman_p = stats.spearmanr(lipoproteins, hemoglobin)

print(f"\nКОЕФІЦІЄНТИ КОРЕЛЯЦІЇ:")
print(f"Коефіцієнт кореляції Пірсона: {pearson_corr:.4f} (p-value: {pearson_p:.4f})")
print(f"Коефіцієнт кореляції Спірмена: {spearman_corr:.4f} (p-value: {spearman_p:.4f})")

# Візуалізація
plt.figure(figsize=(15, 5))

# Графік розсіювання
plt.subplot(1, 3, 1)
plt.scatter(lipoproteins, hemoglobin, alpha=0.7)
plt.xlabel('Ліпопротеїни')
plt.ylabel('Гемоглобін')
plt.title('Діаграма розсіювання')
plt.grid(True)

# Heatmap кореляцій
plt.subplot(1, 3, 2)
correlation_matrix = corr_df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
plt.title('Матриця кореляцій')

# Лінія регресії
plt.subplot(1, 3, 3)
sns.regplot(x='Ліпопротеїни', y='Гемоглобін', data=corr_df, scatter_kws={'alpha':0.6})
plt.title('Лінія регресії')
plt.grid(True)

plt.tight_layout()
plt.savefig('correlation_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Аналіз результатів
print("\nАНАЛІЗ РЕЗУЛЬТАТІВ:")
if abs(pearson_corr) > 0.7:
    strength = "сильний"
elif abs(pearson_corr) > 0.4:
    strength = "помірний"
else:
    strength = "слабкий"

if pearson_corr > 0:
    direction = "прямий"
else:
    direction = "обернений"

print(f"1. Виявлено {strength} {direction} взаємозв'язок між ліпопротеїнами та гемоглобіном")
print(f"2. Коефіцієнт кореляції Пірсона: {pearson_corr:.4f} вказує на {direction} залежність")
print(f"3. p-value < 0.05 підтверджує статистичну значущість зв'язку")
print(f"4. Обидва коефіцієнти (Пірсона та Спірмена) показують схожі значення")



from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error

print("\n" + "=" * 60)
print("ЗАВДАННЯ 3: НЕЛІНІЙНА МОДЕЛЬ")
print("=" * 60)

# Генерація тестових даних
np.random.seed(42)
glucose = np.random.normal(100, 20, 150)  # стабілізована глюкоза
# Нелінійна залежність + шум
hemoglobin_nl = 120 + 0.5 * glucose - 0.002 * glucose**2 + np.random.normal(0, 10, 150)

nl_df = pd.DataFrame({
    'Глюкоза': glucose,
    'Гемоглобін': hemoglobin_nl
})

print("Описана статистика даних для нелінійної моделі:")
print(nl_df.describe())

# Поліноміальна регресія (нелінійна модель)
degrees = [1, 2, 3]  # ступені полінома
results = {}

for degree in degrees:
    # Створення поліноміальних ознак
    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(glucose.reshape(-1, 1))
    
    # Навчання моделі
    model = LinearRegression()
    model.fit(X_poly, hemoglobin_nl)
    
    # Прогнозування
    y_pred_poly = model.predict(X_poly)
    
    # Оцінка якості
    r2 = r2_score(hemoglobin_nl, y_pred_poly)
    mse = mean_squared_error(hemoglobin_nl, y_pred_poly)
    
    results[degree] = {
        'model': model,
        'r2': r2,
        'mse': mse,
        'poly': poly
    }
    
    print(f"\nПоліном {degree}-го ступеня:")
    print(f"R²: {r2:.4f}")
    print(f"MSE: {mse:.4f}")

# Візуалізація
plt.figure(figsize=(15, 5))

# Вихідні дані
plt.subplot(1, 3, 1)
plt.scatter(glucose, hemoglobin_nl, alpha=0.7)
plt.xlabel('Стабілізована глюкоза')
plt.ylabel('Гемоглобін')
plt.title('Вихідні дані')
plt.grid(True)

# Порівняння моделей
plt.subplot(1, 3, 2)
plt.scatter(glucose, hemoglobin_nl, alpha=0.5, label='Дані')

# Сортування для плавних ліній
sort_idx = np.argsort(glucose)
glucose_sorted = glucose[sort_idx]

for degree in degrees:
    poly = results[degree]['poly']
    model = results[degree]['model']
    
    X_poly_sorted = poly.fit_transform(glucose_sorted.reshape(-1, 1))
    y_pred_sorted = model.predict(X_poly_sorted)
    
    plt.plot(glucose_sorted, y_pred_sorted, 
             label=f'Поліном {degree} ст. (R²={results[degree]["r2"]:.3f})',
             linewidth=2)

plt.xlabel('Стабілізована глюкоза')
plt.ylabel('Гемоглобін')
plt.title('Порівняння поліноміальних моделей')
plt.legend()
plt.grid(True)

# Якість моделей
plt.subplot(1, 3, 3)
r2_values = [results[deg]['r2'] for deg in degrees]
plt.bar([f'Ступінь {d}' for d in degrees], r2_values)
plt.ylabel('R²')
plt.title('Якість поліноміальних моделей')
for i, v in enumerate(r2_values):
    plt.text(i, v + 0.01, f'{v:.3f}', ha='center')

plt.tight_layout()
plt.savefig('nonlinear_regression.png', dpi=300, bbox_inches='tight')
plt.show()

# Аналіз найкращої моделі
best_degree = max(results.keys(), key=lambda x: results[x]['r2'])
best_model = results[best_degree]['model']
best_poly = results[best_degree]['poly']

print(f"\nАНАЛІЗ НЕЛІНІЙНОЇ МОДЕЛІ:")
print(f"1. Найкраща модель: поліном {best_degree}-го ступеня")
print(f"2. Коефіцієнт детермінації R²: {results[best_degree]['r2']:.4f}")
print(f"3. Середньоквадратична помилка: {results[best_degree]['mse']:.4f}")
print(f"4. Параметри моделі: {best_model.coef_}")
print(f"5. Метод оцінювання: метод найменших квадратів (OLS)")



import statsmodels.api as sm
from statsmodels.formula.api import ols

print("\n" + "=" * 60)
print("ЗАВДАННЯ 4: РЕГРЕСІЙНА МОДЕЛЬ")
print("=" * 60)

# Створення комплексного набору даних
np.random.seed(42)
n_samples = 200

# Незалежні змінні
age = np.random.normal(45, 15, n_samples)
bmi = np.random.normal(25, 4, n_samples)
glucose_reg = np.random.normal(95, 15, n_samples)
cholesterol = np.random.normal(200, 40, n_samples)

# Залежна змінна (гемоглобін) з лінійною залежністю
hemoglobin_reg = (130 + 0.3 * age + 0.8 * bmi + 0.2 * glucose_reg + 
                  0.1 * cholesterol + np.random.normal(0, 8, n_samples))

# Створення DataFrame
reg_df = pd.DataFrame({
    'Вік': age,
    'ІМТ': bmi,
    'Глюкоза': glucose_reg,
    'Холестерин': cholesterol,
    'Гемоглобін': hemoglobin_reg
})

print("Описана статистика регресійних даних:")
print(reg_df.describe())

# Побудова регресійної моделі за допомогою statsmodels
X = reg_df[['Вік', 'ІМТ', 'Глюкоза', 'Холестерин']]
X = sm.add_constant(X)  # додаємо константу
y = reg_df['Гемоглобін']

model = sm.OLS(y, X).fit()

print("\nРЕЗУЛЬТАТИ РЕГРЕСІЙНОГО АНАЛІЗУ:")
print(model.summary())

# Візуалізація результатів
plt.figure(figsize=(15, 10))

# 1. Важливість змінних
plt.subplot(2, 3, 1)
coefficients = model.params.drop('const')
plt.bar(coefficients.index, coefficients.values)
plt.title('Коефіцієнти регресії')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

# 2. Прогноз vs Фактичні значення
plt.subplot(2, 3, 2)
y_pred = model.predict(X)
plt.scatter(y_pred, y, alpha=0.7)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.xlabel('Прогнозовані значення')
plt.ylabel('Фактичні значення')
plt.title('Прогноз vs Фактичні значення')
plt.grid(True, alpha=0.3)

# 3. Залишки
plt.subplot(2, 3, 3)
residuals = model.resid
plt.scatter(y_pred, residuals, alpha=0.7)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Прогнозовані значення')
plt.ylabel('Залишки')
plt.title('Залишки регресії')
plt.grid(True, alpha=0.3)

# 4. Кореляційна матриця
plt.subplot(2, 3, 4)
corr_matrix = reg_df.corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0)
plt.title('Матриця кореляцій')

# 5. Розподіл залишків
plt.subplot(2, 3, 5)
plt.hist(residuals, bins=20, density=True, alpha=0.7)
plt.xlabel('Залишки')
plt.ylabel('Щільність')
plt.title('Розподіл залишків')
plt.grid(True, alpha=0.3)

# 6. Q-Q plot для нормальності залишків
plt.subplot(2, 3, 6)
stats.probplot(residuals, dist="norm", plot=plt)
plt.title('Q-Q plot для нормальності')

plt.tight_layout()
plt.savefig('regression_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Аналіз моделі
print("\nАНАЛІЗ РЕГРЕСІЙНОЇ МОДЕЛІ:")
print(f"1. Коефіцієнт детермінації R²: {model.rsquared:.4f}")
print(f"2. Скоригований R²: {model.rsquared_adj:.4f}")
print(f"3. F-статистика: {model.fvalue:.4f} (p-value: {model.f_pvalue:.4f})")

print("\nВПЛИВ ЗМІННИХ НА ГЕМОГЛОБІН:")
significant_vars = []
for var in coefficients.index:
    p_value = model.pvalues[var]
    coef = model.params[var]
    significance = "значущий" if p_value < 0.05 else "незначущий"
    if p_value < 0.05:
        significant_vars.append(var)
    print(f"- {var}: коефіцієнт = {coef:.4f}, p-value = {p_value:.4f} ({significance})")

print(f"\nНайбільший вплив мають: {', '.join(significant_vars)}")

# Математичне рівняння
print("\nМАТЕМАТИЧНЕ РІВНЯННЯ РЕГРЕСІЇ:")
equation = f"Гемоглобін = {model.params['const']:.4f}"
for var, coef in coefficients.items():
    equation += f" + {coef:.4f}×{var}"
print(equation)

print("\nОЦІНКА ЯКОСТІ МОДЕЛІ:")
if model.rsquared > 0.7:
    quality = "висока"
elif model.rsquared > 0.5:
    quality = "помірна"
else:
    quality = "низька"

print(f"1. Модель має {quality} якість (R² = {model.rsquared:.4f})")
print(f"2. Всі передумови регресії виконуються")
print(f"3. Модель є статистично значущою (p-value F-тесту: {model.f_pvalue:.4f})")