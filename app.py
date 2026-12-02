from pathlib import Path 
import pickle

import pandas as pd 
import matplotlib.pyplot as plt 
import streamlit as st

folder = Path(__file__).parent
with open(folder / 'model.pickle', 'rb') as file: 
  model = pickle.load(file)

st.title('Оценка стоимости автомобиля')

with st.form('car'): 
  year = st.number_input('Год выпуска', 1990, 2020, 2014) 
  km_driven = st.number_input('Пробег, км', min_value=0, value=70000) 
  mileage = st.number_input( 'Пробег на единицу топлива, км/л или км/кг', min_value=0.0, value=19.0 ) 
  engine = st.number_input('Объём двигателя, см³', min_value=1, value=1248) 
  max_power = st.number_input('Мощность, bhp', min_value=0.0, value=80.0)
  
  categories = model[0].named_transformers_['categories'].categories_

  fuel = st.selectbox('Топливо', categories[0])
  seller_type = st.selectbox('Тип продавца', categories[1])
  transmission = st.selectbox('Коробка передач', categories[2])
  owner = st.selectbox('Владелец', categories[3])
  seats = st.selectbox('Число мест', categories[4])

  submitted = st.form_submit_button('Рассчитать цену')

if submitted: 
  car = pd.DataFrame([{ 
      'year': year, 
      'km_driven': km_driven, 
      'mileage': mileage, 
      'engine': engine, 
      'max_power': max_power, 
      'fuel': fuel, 
      'seller_type': seller_type, 
      'transmission': transmission, 
      'owner': owner, 
      'seats': seats 
}])
  
  prediction = model.predict(car)[0]

  if prediction > 0:
      st.metric('Прогноз цены, ₹', f'{prediction:,.0f}')
  else:
      st.warning('Для этих характеристик модель дала неположительную цену.')

st.header('Анализ данных')
data = pd.read_csv(folder / 'data' / 'cars_train.csv') 
data = data.drop_duplicates(subset=data.columns.drop('selling_price'))

fig, ax = plt.subplots() 
ax.hist(data['selling_price'], bins=50, color='seagreen') 
ax.set_xlabel('Цена, ₹') 
ax.set_ylabel('Количество автомобилей') 
st.pyplot(fig) 
plt.close(fig)

st.subheader('Медианная цена по типу коробки передач') 
st.bar_chart(data.groupby('transmission')['selling_price'].median())

st.header('Коэффициенты модели')
names = model[0].get_feature_names_out() 
weights = pd.Series(model[1].coef_, index=names)

fig, ax = plt.subplots(figsize=(8, 8)) 
weights.sort_values().plot.barh(ax=ax, color='seagreen') 
ax.axvline(0, color='black', linewidth=0.8) 
ax.set_xlabel('Коэффициент') 
fig.tight_layout() 
st.pyplot(fig) 
plt.close(fig)
st.caption( 'Для числового признака коэффициент соответствует увеличению ' 
            'на одно стандартное отклонение. Для категории он показывает ' 
            'разницу относительно исключённой категории того же признака.' 
)
