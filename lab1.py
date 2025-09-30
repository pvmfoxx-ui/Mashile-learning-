import numpy as np
import pandas as pd
from matplotlib import pyplot as plt


data = pd.read_csv('titanic_train.csv', index_col='PassengerId')


def age_category(age):
    if age < 30:
        return 1
    elif age < 55:
        return 2
    elif age >= 55:
        return 3



data['Age_category'] = data['Age'].apply(age_category)

# Задание 1
gender_count = data['Sex'].value_counts()
print("Задание 1:")
print(f"Мужчины: {gender_count['male']}")
print(f"Женщины: {gender_count['female']}")
print()

# Задание 2
pclass_by_sex = data.groupby(['Sex', 'Pclass']).size().reset_index()
pclass_by_sex.columns = ['Пол', 'Класс', 'Количество']
print("Задание 2:")
print("Распределение по классам:")
print(pclass_by_sex.to_string(index=False))
print(f"Людей во втором классе: {len(data[data['Pclass'] == 2])}")
print()

# Задание 3
fare_median = data['Fare'].median()
fare_std = data['Fare'].std()
print("Задание 3:")
print(f"Медиана Fare: {fare_median:.2f}")
print(f"Стандартное отклонение Fare: {fare_std:.2f}")
print()

# Задание 4
age_by_survival = data.groupby('Survived')['Age'].mean()
print("Задание 4:")
print(f"Средний возраст выживших: {age_by_survival[1]:.2f}")
print(f"Средний возраст погибших: {age_by_survival[0]:.2f}")
print(f"Выжившие старше: {'Да' if age_by_survival[1] > age_by_survival[0] else 'Нет'}")
print()

# Задание 5
young = data[data['Age'] < 30]
old = data[data['Age'] > 60]

young_survival_rate = young['Survived'].mean() * 100
old_survival_rate = old['Survived'].mean() * 100

print("Задание 5:")
print(f"Выживаемость молодежи (<30): {young_survival_rate:.1f}%")
print(f"Выживаемость пожилых (>60): {old_survival_rate:.1f}%")
print()

# Задание 6
survival_by_sex = data.groupby('Sex')['Survived'].mean() * 100
print("Задание 6:")
print(f"Выживаемость мужчин: {survival_by_sex['male']:.1f}%")
print(f"Выживаемость женщин: {survival_by_sex['female']:.1f}%")
print()

# Задание 7
male_passengers = data[data['Sex'] == 'male']
# Извлекаем имена из полного имени
male_names = male_passengers['Name'].str.split(',').str[1].str.split('.').str[1].str.strip()
popular_name = male_names.value_counts().index[0]
print("Задание 7:")
print(f"Самое популярное мужское имя: {popular_name}")
print()

# Задание 8
age_by_class_sex = data.groupby(['Pclass', 'Sex'])['Age'].mean()
print("Задание 8:")
print("Средний возраст по классам и полу:")
print(age_by_class_sex)
print()

# Проверка утверждений
print("Проверка утверждений:")
print(f"Мужчины 1 класса старше 40: {age_by_class_sex.loc[(1, 'male')] > 40}")
print(f"Женщины 1 класса старше 40: {age_by_class_sex.loc[(1, 'female')] > 40}")

# Сравнение среднего возраста между классами
avg_age_by_class = data.groupby('Pclass')['Age'].mean()
print(f"1 класс старше 2: {avg_age_by_class[1] > avg_age_by_class[2]}")
print(f"2 класс старше 3: {avg_age_by_class[2] > avg_age_by_class[3]}")