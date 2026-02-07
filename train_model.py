import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
import joblib  # For saving model

# =========================
# LOAD & CLEAN DATA
# =========================
df = pd.read_csv("/content/climate_raw_data.csv")

# Only GCAG dataset
df = df[df['Source'] == 'gcag']

# Drop NaNs
df = df.dropna(subset=['Mean', 'Year'])

# =========================
# YEAR-WISE AVERAGE (Anomaly)
# =========================
processed_df = df.groupby('Year')['Mean'].mean().reset_index()
processed_df.columns = ['Year', 'Avg_Anomaly']  # Using anomaly as per dataset

# =========================
# MODEL PREPARATION
# =========================
X = processed_df[['Year']]
y = processed_df['Avg_Anomaly']

# Polynomial Regression (degree 2)
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

poly_model = LinearRegression()
poly_model.fit(X_poly, y)

# =========================
# SAVE MODEL & POLY TRANSFORMER (for web app integration)
# =========================
joblib.dump(poly_model, "climate_temp_model.pkl")
joblib.dump(poly, "poly_transformer.pkl")
processed_df.to_csv("processed_gcag_data.csv", index=False)
print("✅ Model, transformer, and processed dataset saved!")

# =========================
# ADMIN INPUT
# =========================
admin_future_year = int(input("Admin: Enter future year for prediction: "))

# =========================
# FUTURE PREDICTION
# =========================
last_year = processed_df['Year'].max()
future_years = np.arange(last_year + 1, admin_future_year + 1)

all_years = np.concatenate([processed_df['Year'].values, future_years])
all_predictions = poly_model.predict(poly.transform(all_years.reshape(-1,1)))

# =========================
# PLOTLY VISUALIZATION
# =========================
fig = go.Figure()

# Historical Anomaly
fig.add_trace(go.Scatter(
    x=processed_df['Year'],
    y=processed_df['Avg_Anomaly'],
    mode='lines+markers',
    name='Historical Temp Anomaly',
    marker=dict(color='blue', size=8),
    line=dict(color='blue', width=2),
    hovertemplate='Year: %{x}<br>Anomaly: %{y:.2f}°C<extra></extra>'
))

# Predicted (Past + Future)
fig.add_trace(go.Scatter(
    x=all_years,
    y=all_predictions,
    mode='lines+markers',
    name='Predicted Temp Anomaly',
    marker=dict(color='orange', size=8),
    line=dict(color='orange', width=2, dash='dash'),
    customdata=np.concatenate([processed_df['Avg_Anomaly'].values, [None]*len(future_years)]),
    hovertemplate='Year: %{x}<br>Predicted Anomaly: %{y:.2f}°C<extra></extra>'
))

# Layout
fig.update_layout(
    title="Climate Change Trend Analysis (Temperature Anomaly)",
    xaxis_title="Year",
    yaxis_title="Temperature Anomaly (°C)",
    template="plotly_white",
    hovermode="closest",
    legend=dict(font=dict(size=12)),
    xaxis=dict(tickmode='linear', dtick=max(1,(len(all_years)//10))),
    yaxis=dict(showgrid=True, gridcolor='lightgrey')
)

fig.show()