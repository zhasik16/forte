import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

def create_risk_gauge(probability):
    """Создает красивый индикатор риска с белым фоном"""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = probability * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "РИСК МОШЕННИЧЕСТВА", 'font': {'size': 20, 'color': 'black'}},
        number = {'font': {'size': 40, 'color': 'black'}},
        delta = {'reference': 50, 'font': {'size': 20}},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue", 'tickfont': {'color': 'black'}},
            'bar': {'color': "red" if probability > 0.5 else "green"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 20], 'color': '#00FF00'},
                {'range': [20, 50], 'color': '#FFFF00'},
                {'range': [50, 80], 'color': '#FFA500'},
                {'range': [80, 100], 'color': '#FF0000'}],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': 50}}
    ))
    
    fig.update_layout(
        height=300, 
        font={'color': "black", 'family': "Arial"},
        paper_bgcolor='white',
        plot_bgcolor='white'
    )
    return fig

def create_shap_plot(shap_values, feature_names):
    """Создает красивый SHAP график с белым фоном"""
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'shap_value': shap_values
    }).sort_values('shap_value', key=abs, ascending=False).head(10)
    
    # Улучшаем названия фич для читаемости
    feature_importance['feature_clean'] = feature_importance['feature'].apply(
        lambda x: x.replace('_', ' ').title() if len(x) < 30 else x[:27] + '...'
    )
    
    fig = px.bar(feature_importance, 
                 x='shap_value', 
                 y='feature_clean',
                 orientation='h',
                 color=feature_importance['shap_value'] > 0,
                 color_discrete_map={True: '#FF4B4B', False: '#00D4AA'},
                 title='<b>Топ-10 факторов влияния на решение</b>',
                 labels={'shap_value': 'Влияние (SHAP value)', 'feature_clean': 'Факторы'})
    
    fig.update_layout(
        showlegend=False,
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(size=12, color='black'),
        height=400,
        xaxis=dict(gridcolor='lightgray'),
        yaxis=dict(gridcolor='lightgray')
    )
    
    return fig