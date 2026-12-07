"""INFO-6151: Gold price dashboard. Run: python -m streamlit run app.py"""
from pathlib import Path
import calendar
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, accuracy_score

st.set_page_config(page_title='Gold Price Analytics', page_icon='📊', layout='wide')
GOLD = '#D4AF37'

@st.cache_data
def load_data(path):
    df = pd.read_csv(path, sep=';')
    df['Date'] = pd.to_datetime(df['Date'], format='%Y.%m.%d %H:%M')
    df = df.sort_values('Date').drop_duplicates('Date')
    df = df.loc[df.Date.between('2004-01-01', '2024-12-31 23:59:59')].copy()
    cols = ['Open','High','Low','Close','Volume']
    df[cols] = df[cols].apply(pd.to_numeric, errors='coerce')
    df = df.dropna(subset=cols)
    df = df.loc[(df[['Open','High','Low','Close']] > 0).all(axis=1) & (df.Volume >= 0) & (df.High >= df[['Open','Close','Low']].max(axis=1)) & (df.Low <= df[['Open','Close']].min(axis=1))].reset_index(drop=True)
    df['Daily_Returns'] = df.Close.pct_change() * 100
    df['MA_50'] = df.Close.rolling(50).mean()
    df['MA_200'] = df.Close.rolling(200).mean()
    df['Volatility_30'] = df.Daily_Returns.rolling(30).std()
    return df

@st.cache_data
def model_results(df):
    x = df[['Date','Close','MA_50','MA_200','Daily_Returns','Volatility_30']].copy()
    for lag in [1,2,3,5]:
        x[f'Lag_{lag}'] = x.Close.shift(lag)
    change = x.Close.diff()
    gain = change.clip(lower=0).rolling(14).mean()
    loss = (-change.clip(upper=0)).rolling(14).mean()
    x['RSI'] = 100 * gain / (gain + loss).replace(0, np.nan)
    x['MACD'] = x.Close.ewm(span=12, adjust=False).mean() - x.Close.ewm(span=26, adjust=False).mean()
    x['Target'] = x.Close.shift(-1)
    x['TargetDate'] = x.Date.shift(-1)
    x = x.dropna().reset_index(drop=True)
    features = ['Close','MA_50','MA_200','Daily_Returns','Volatility_30','Lag_1','Lag_2','Lag_3','Lag_5','RSI','MACD']
    x['Direction'] = (x.Target > x.Close).astype(int)
    split = int(len(x)*0.8)
    train, test = x.iloc[:split], x.iloc[split:]
    X_train, X_test = train[features], test[features]
    y_train, y_test = train.Target, test.Target
    predictions = pd.DataFrame({'Date':test.TargetDate.to_numpy(), 'Actual':y_test.to_numpy(), 'Naive baseline':test.Close.to_numpy()})
    scores = []
    for name, model in [('Linear Regression', LinearRegression()), ('Random Forest', RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=42, n_jobs=-1))]:
        model.fit(X_train,y_train)
        predictions[name] = model.predict(X_test)
    for name in ['Linear Regression','Random Forest','Naive baseline']:
        pred = predictions[name]
        scores.append({'Model':name,'RMSE':float(np.sqrt(mean_squared_error(y_test,pred))), 'MAPE (%)':float(mean_absolute_percentage_error(y_test,pred)*100)})
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42))
    clf.fit(X_train,train.Direction)
    accuracy = accuracy_score(test.Direction,clf.predict(X_test))
    majority = int(train.Direction.mode().iloc[0])
    baseline_accuracy = accuracy_score(test.Direction,np.full(len(test),majority))
    return predictions, pd.DataFrame(scores), accuracy, baseline_accuracy

def show(fig):
    fig.update_layout(margin=dict(l=20,r=20,t=45,b=20))
    st.plotly_chart(fig)

def main():
    st.title('Gold Price Analytics Dashboard')
    st.caption('INFO-6151 | XAU/USD | Historical analysis and predictive modeling | 2004–2024')
    path = Path(__file__).resolve().parent / 'gold_daily.csv'
    if not path.exists():
        st.error('Place gold_daily.csv in the same folder as app.py.')
        st.stop()
    df = load_data(str(path))
    if len(df) < 300:
        st.error('Insufficient valid daily observations.')
        st.stop()
    st.header('Market overview')
    ath = df.loc[df.Close.idxmax()]
    growth = (df.Close.iloc[-1]/df.Close.iloc[0]-1)*100
    a,b,c,d = st.columns(4)
    a.metric('Latest dataset close', f'${df.Close.iloc[-1]:,.2f}')
    b.metric('Highest closing price', f'${ath.Close:,.2f}')
    c.metric('Highest close date', ath.Date.strftime('%b %d, %Y'))
    d.metric('Total growth since first close', f'{growth:,.2f}%')
    st.caption('Chart 8 | Highest close within the dataset, not a live or global all-time record. Growth uses first and last available closes.')
    st.subheader('1. Long-term price trend')
    fig = px.line(df,x='Date',y=['Close','MA_50','MA_200'],labels={'value':'Price (USD)','variable':'Series'},color_discrete_sequence=[GOLD,'#60a5fa','#ef4444'])
    show(fig)
    st.header('Historical analysis')
    a,b = st.columns(2)
    with a:
        st.subheader('2. Annual returns')
        annual = df.groupby(df.Date.dt.year).Close.last().pct_change().mul(100).dropna()
        colors = [GOLD if y==annual.idxmax() else '#991b1b' if y==annual.idxmin() else '#22c55e' if v>=0 else '#ef4444' for y,v in annual.items()]
        fig=go.Figure(go.Bar(x=annual.index,y=annual.values,marker_color=colors))
        fig.update_layout(yaxis_title='Return (%)',xaxis_title='Year')
        show(fig)
        st.caption(f'Best: {annual.idxmax()} ({annual.max():.2f}%) | Worst: {annual.idxmin()} ({annual.min():.2f}%). First year excluded because prior year-end close is unavailable.')
    with b:
        st.subheader('3. Rolling 30-day volatility')
        fig=px.line(df,x='Date',y='Volatility_30',labels={'Volatility_30':'Daily return std. dev. (%)'},color_discrete_sequence=[GOLD])
        for label,date in [('Financial crisis','2008-09-15'),('Gold sell-off','2013-04-15'),('Brexit','2016-06-24'),('COVID-19','2020-03-11')]:
            fig.add_vline(x=pd.Timestamp(date).timestamp()*1000,line_dash='dot',line_color='gray')
            fig.add_annotation(x=date,y=1,yref='paper',text=label,showarrow=False,textangle=-90,yanchor='top',font=dict(size=10))
        show(fig)
        st.caption('Standard deviation of daily percentage returns over 30 observations; not annualized.')
    st.subheader('4. Monthly seasonality')
    monthly = df.set_index('Date').Close.groupby(df.Date.dt.to_period('M').to_numpy()).last().pct_change().mul(100)
    avg = monthly.groupby(monthly.index.month).mean().reindex(range(1, 13))
    months = list(calendar.month_abbr)[1:]
    fig = go.Figure(go.Bar(
        x=months, y=avg.values,
        marker_color=['#2ECC71' if value >= 0 else '#E74C3C' for value in avg],
        text=[f'{value:.2f}%' if pd.notna(value) else '' for value in avg],
        textposition='outside', cliponaxis=False,
        hovertemplate='%{x}: %{y:.2f}%<extra></extra>'
    ))
    fig.add_hline(y=0, line_color='gray', line_width=1)
    fig.update_layout(height=420, xaxis_title='Month',
                      yaxis_title='Average monthly return (%)',
                      xaxis=dict(categoryorder='array', categoryarray=months),
                      showlegend=False)
    show(fig)
    st.caption(f'Average monthly return: strongest {calendar.month_name[int(avg.idxmax())]} ({avg.max():.2f}%), weakest {calendar.month_name[int(avg.idxmin())]} ({avg.min():.2f}%).')
    st.header('Recent price action')
    st.subheader('5. Interactive candlestick and volume')
    recent=df.loc[df.Date>=df.Date.max()-pd.DateOffset(months=6)]
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,row_heights=[.75,.25],vertical_spacing=.04)
    fig.add_trace(go.Candlestick(x=recent.Date,open=recent.Open,high=recent.High,low=recent.Low,close=recent.Close,name='Price'),row=1,col=1)
    fig.add_trace(go.Bar(x=recent.Date,y=recent.Volume,marker_color=GOLD,name='Volume'),row=2,col=1)
    fig.update_layout(height=550,xaxis_rangeslider_visible=False,showlegend=False)
    fig.update_yaxes(title_text='USD',row=1,col=1)
    fig.update_yaxes(title_text='Volume (dataset units)',row=2,col=1)
    show(fig)
    st.caption('Most recent six months of the historical dataset. Hover, zoom and pan to explore.')
    st.header('Machine learning')
    predictions,scores,accuracy,baseline_accuracy=model_results(df)
    st.subheader('6. Next-observation closing price prediction')
    selected=st.selectbox('Forecasting model',['Linear Regression','Random Forest'])
    row=scores.loc[scores.Model==selected].iloc[0]
    rmse=float(row.RMSE)
    mape=float(row['MAPE (%)'])
    a,b=st.columns(2)
    a.metric('RMSE',f'${rmse:.2f}')
    b.metric('MAPE',f'{mape:.2f}%')
    show(px.line(predictions,x='Date',y=['Actual',selected,'Naive baseline'],labels={'value':'Closing price (USD)','variable':'Series'}))
    st.dataframe(scores.round(3),hide_index=True)
    st.caption('Chronological 80/20 split after feature preparation. One-step predictions use observed historical inputs, not recursive future forecasts. Naive baseline predicts the current close.')
    st.subheader('7. Next-observation price direction')
    a,b=st.columns(2)
    a.metric('Logistic Regression accuracy',f'{accuracy:.2%}')
    b.metric('Majority baseline accuracy',f'{baseline_accuracy:.2%}')
    fig=go.Figure(go.Bar(x=['Logistic Regression','Training majority baseline'],y=[accuracy*100,baseline_accuracy*100],marker_color=[GOLD,'#64748b']))
    fig.update_layout(yaxis_title='Accuracy (%)',yaxis_range=[0,100])
    show(fig)
    st.caption('Up means next close exceeds current close; otherwise non-up. Baseline uses the majority class in training only. Three fitted models: Linear Regression, Random Forest and Logistic Regression.')
    st.divider()
    st.caption('Historical analysis for educational purposes. No live prices or investment recommendations.')

if __name__=='__main__':
    main()
