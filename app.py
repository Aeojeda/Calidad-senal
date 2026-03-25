# =============================================================================
# PROYECTO DASH - ANÁLISIS DE CALIDAD DE SEÑAL v4
# FIXES: sin figure_factory, sin trendline='ols', try/except en todas las figuras
# =============================================================================

import warnings
warnings.filterwarnings('ignore')
import traceback

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import chi2_contingency
import scipy.stats as stats_

try:
    from statsmodels.stats.diagnostic import acorr_ljungbox as _sm_ljb
    from statsmodels.tsa.stattools import acf as _sm_acf
    STATSMODELS_OK = True
except ImportError:
    STATSMODELS_OK = False

def acf_func(x, nlags=20):
    if STATSMODELS_OK:
        try: return _sm_acf(x, nlags=nlags, fft=False)
        except: pass
    n = len(x); xc = np.array(x) - np.mean(x)
    r = np.correlate(xc, xc, mode='full')[n-1:]; r /= r[0]
    return r[:nlags+1]

def ljungbox(x, lag=10):
    if STATSMODELS_OK:
        try: return float(_sm_ljb(x, lags=[lag], return_df=True)['lb_pvalue'].values[0])
        except: pass
    n = len(x); acfv = acf_func(x, nlags=lag)
    Q = n*(n+2)*np.sum([(acfv[k]**2)/(n-k) for k in range(1,lag+1)])
    return float(1 - stats_.chi2.cdf(Q, df=lag))

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (confusion_matrix, roc_auc_score,
    precision_score, recall_score, accuracy_score, f1_score,
    roc_curve, mean_absolute_percentage_error, mean_squared_error, r2_score)

try:
    from xgboost import XGBClassifier; XGBOOST_OK = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier as XGBClassifier; XGBOOST_OK = False

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

import dash
from dash import dcc, html, dash_table, Input, Output
import dash_bootstrap_components as dbc

# =============================================================================
# DATOS
# =============================================================================
DATA_PATH        = "datos2.xlsx"
df_raw           = pd.read_excel(DATA_PATH)
INTENSIDAD_MAP   = {1: "1-Baja", 2: "2-Media", 3: "3-Optima"}
COLORS_INT       = {1: "#ef4444", 2: "#f59e0b", 3: "#10b981"}
COLOR_MAP        = {"1-Baja": "#ef4444", "2-Media": "#f59e0b", "3-Optima": "#10b981"}
TARGET           = 'intensidad'
NUMERIC_COLS     = ['distancia','altitud','frecuencia_mhz','potencia_transmision_dbm','canal_interferencia']
CATEGORICAL_COLS = ['obstaculos','clima','tipo_terreno','direccion_antena','hora_dia']

df = df_raw.copy()
df['intensidad_label'] = df[TARGET].map(INTENSIDAD_MAP)

df_enc = df.copy()
le = LabelEncoder()
for col in CATEGORICAL_COLS:
    df_enc[col+'_enc'] = le.fit_transform(df_enc[col])

ENC_FEATS = NUMERIC_COLS + [c+'_enc' for c in CATEGORICAL_COLS]
X = df_enc[ENC_FEATS]; y = df_enc[TARGET]
scaler = StandardScaler(); X_scaled = scaler.fit_transform(X)
X_train,X_test,y_train,y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42, stratify=y)

# =============================================================================
# MODELOS
# =============================================================================
def train_classifiers():
    models = {
        'Naive Bayes':   GaussianNB(),
        'K-NN':          KNeighborsClassifier(n_neighbors=7),
        'Logistic L1':   LogisticRegression(penalty='l1',solver='saga',C=1.0,max_iter=5000,random_state=42),
        'Logistic L2':   LogisticRegression(penalty='l2',solver='lbfgs',C=1.0,max_iter=5000,random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=200,max_depth=6,random_state=42),
        'SVM':           SVC(kernel='rbf',C=1.0,probability=True,random_state=42),
    }
    if XGBOOST_OK:
        models['XGBoost'] = XGBClassifier(n_estimators=200,max_depth=4,
                                           learning_rate=0.1,use_label_encoder=False,
                                           eval_metric='mlogloss',random_state=42)
    results = {}
    for name, model in models.items():
        try:
            if name == 'XGBoost':
                model.fit(X_train, y_train-1)
                yp = model.predict(X_test)+1
                yprob = model.predict_proba(X_test)
            else:
                model.fit(X_train, y_train)
                yp = model.predict(X_test)
                yprob = model.predict_proba(X_test)
            y_bin = label_binarize(y_test, classes=[1,2,3])
            aucs = []
            for i in range(3):
                try: aucs.append(roc_auc_score(y_bin[:,i], yprob[:,i]))
                except: aucs.append(np.nan)
            results[name] = {
                'y_pred':  yp,
                'y_prob':  yprob,
                'precision': precision_score(y_test,yp,average='weighted',zero_division=0),
                'recall':    recall_score(y_test,yp,average='weighted',zero_division=0),
                'accuracy':  accuracy_score(y_test,yp),
                'f1':        f1_score(y_test,yp,average='weighted',zero_division=0),
                'auc':       float(np.nanmean(aucs)),
                'cm':        confusion_matrix(y_test,yp).tolist(),
            }
        except Exception as e:
            print(f"[TRAIN ERROR] {name}: {e}")
    return results

def train_regressors():
    Xtr,Xte,ytr,yte = train_test_split(X_scaled,y.astype(float),test_size=0.25,random_state=42)
    models = {'K-NN':KNeighborsRegressor(7),'Reg. Lineal':LinearRegression(),'Ridge':Ridge(alpha=1.0)}
    results = {}
    for name, model in models.items():
        try:
            model.fit(Xtr,ytr); yp=model.predict(Xte); resid=yte.values-yp
            results[name] = {
                'y_pred': yp.tolist(), 'y_test': yte.values.tolist(), 'residuals': resid.tolist(),
                'mape':   float(mean_absolute_percentage_error(yte,yp)*100),
                'rmse':   float(np.sqrt(mean_squared_error(yte,yp))),
                'r2':     float(r2_score(yte,yp)),
                'lb_pval':ljungbox(resid),
                'jb_pval':float(stats_.jarque_bera(resid)[1]),
                'acf_vals':acf_func(resid,nlags=20).tolist(),
            }
        except Exception as e:
            print(f"[TRAIN ERROR] {name}: {e}")
    return results

print("Training models...")
clf_results = train_classifiers()
reg_results = train_regressors()
clf_list = list(clf_results.keys())
reg_list = list(reg_results.keys())
print(f"Models trained: {clf_list}, {reg_list}")

# =============================================================================
# COLORES Y ESTILOS
# =============================================================================
BG     = "#0a0d14"
CARD   = "#111827"
CARD2  = "#1a2035"
ACCENT = "#6366f1"
GREEN  = "#10b981"
ORANGE = "#f59e0b"
RED    = "#ef4444"
TMPL   = "plotly_dark"

STYLE_CARD = {
    "backgroundColor": CARD, "borderRadius": "12px",
    "padding": "24px", "marginBottom": "20px",
    "border": "1px solid #1e2845",
    "boxShadow": "0 4px 24px rgba(0,0,0,0.5)"
}

def section_title(txt):
    return html.H5(txt, style={
        "color": ACCENT, "borderLeft": f"4px solid {ACCENT}",
        "paddingLeft": "14px", "marginBottom": "18px", "fontWeight": "700"
    })

def kpi(label, value, color=None, sub=""):
    c = color or ACCENT
    return html.Div([
        html.P(label, style={"color":"#6b7280","fontSize":"11px","marginBottom":"2px",
                             "textTransform":"uppercase","letterSpacing":"1px"}),
        html.H3(str(value), style={"color":c,"fontWeight":"800","margin":"0","fontSize":"22px"}),
        html.P(sub, style={"color":"#6b7280","fontSize":"11px","marginBottom":"0"}),
    ], style={"backgroundColor":CARD2,"borderRadius":"10px","padding":"14px 18px",
              "border":f"1px solid {c}33","textAlign":"center","flex":"1"})

def mk_table(data, columns):
    return dash_table.DataTable(
        data=data,
        columns=[{"name":c,"id":c} for c in columns],
        style_table={'overflowX':'auto'},
        style_cell={'backgroundColor':'#0a0d14','color':'#e5e7eb',
                    'border':'1px solid #1e2845','fontSize':'13px',
                    'textAlign':'center','padding':'11px'},
        style_header={'backgroundColor':CARD2,'color':ACCENT,'fontWeight':'700'},
        style_data_conditional=[{'if':{'row_index':'odd'},'backgroundColor':'#0f1520'}],
        sort_action='native'
    )

# Selector de radio como botones vía CSS
def radio_sel(rid, options, default):
    return dbc.RadioItems(
        id=rid,
        options=[{"label":o,"value":o} for o in options],
        value=default,
        inline=True,
        className="radio-btns",
        style={"marginBottom":"18px"}
    )

def dd_sel(did, options, default, width="260px"):
    return dcc.Dropdown(
        id=did, clearable=False,
        options=[{"label":c,"value":c} for c in options],
        value=default,
        style={"borderRadius":"8px","width":width,"marginBottom":"12px"}
    )

# =============================================================================
# FIGURAS — todas con try/except + fallback
# =============================================================================

def empty_fig(msg="Sin datos"):
    fig = go.Figure()
    fig.add_annotation(text=msg, x=0.5, y=0.5, xref="paper", yref="paper",
                       showarrow=False, font=dict(color="#9ca3af", size=14))
    fig.update_layout(template=TMPL, paper_bgcolor=CARD, plot_bgcolor=CARD, height=400)
    return fig

# ── EDA ──────────────────────────────────────────────────────────────────────

def fig_dist(variable, chart_type):
    try:
        fig = go.Figure()
        if chart_type == "Histograma":
            for cls in [1,2,3]:
                vals = df[df[TARGET]==cls][variable].dropna().tolist()
                fig.add_trace(go.Histogram(x=vals, name=INTENSIDAD_MAP[cls],
                                           marker_color=COLORS_INT[cls], opacity=0.75, nbinsx=20))
            fig.update_layout(barmode='overlay')
        elif chart_type == "Boxplot":
            for cls in [1,2,3]:
                vals = df[df[TARGET]==cls][variable].dropna().tolist()
                fig.add_trace(go.Box(y=vals, name=INTENSIDAD_MAP[cls],
                                     marker_color=COLORS_INT[cls], boxmean=True))
            fig.update_layout(boxmode='group')
        elif chart_type == "Violin":
            for cls in [1,2,3]:
                vals = df[df[TARGET]==cls][variable].dropna().tolist()
                fig.add_trace(go.Violin(y=vals, name=INTENSIDAD_MAP[cls],
                                        marker_color=COLORS_INT[cls],
                                        box_visible=True, meanline_visible=True))
            fig.update_layout(violinmode='group')
        fig.update_layout(template=TMPL, height=420, paper_bgcolor=CARD, plot_bgcolor=CARD,
                          title=f"{chart_type} — {variable}", legend_title="Intensidad",
                          font=dict(family="Inter,sans-serif"))
        return fig
    except Exception as e:
        print(f"[fig_dist] {e}"); return empty_fig(f"Error: {e}")

def fig_scatter(xcol, ycol):
    try:
        fig = px.scatter(df, x=xcol, y=ycol, color='intensidad_label',
                         color_discrete_map=COLOR_MAP, opacity=0.75,
                         marginal_x='histogram', marginal_y='histogram',
                         title=f"Dispersión: {xcol} vs {ycol}")
        fig.update_layout(template=TMPL, height=500, paper_bgcolor=CARD, plot_bgcolor=CARD,
                          font=dict(family="Inter,sans-serif"))
        return fig
    except Exception as e:
        print(f"[fig_scatter] {e}"); return empty_fig(f"Error: {e}")

def fig_class_balance():
    try:
        vc  = df[TARGET].value_counts().sort_index()
        pct = vc.values / vc.sum() * 100
        fig = go.Figure(go.Bar(
            x=[INTENSIDAD_MAP[i] for i in vc.index],
            y=vc.values.tolist(),
            marker_color=[COLORS_INT[i] for i in vc.index],
            width=0.45,
            text=[f"{v}  ({p:.1f}%)" for v,p in zip(vc.values,pct)],
            textposition='outside'
        ))
        fig.update_layout(template=TMPL, height=360, paper_bgcolor=CARD, plot_bgcolor=CARD,
                          title="Balance de Clases", yaxis_title="Frecuencia",
                          font=dict(family="Inter,sans-serif"))
        return fig
    except Exception as e:
        print(f"[fig_class_balance] {e}"); return empty_fig()

def fig_corr():
    try:
        corr = df[NUMERIC_COLS+[TARGET]].corr()
        z    = np.round(corr.values, 2)
        cols = corr.columns.tolist()
        text = [[str(v) for v in row] for row in z]
        fig  = go.Figure(go.Heatmap(
            z=z.tolist(), x=cols, y=cols,
            colorscale='RdBu_r', zmid=0,
            text=text, texttemplate="%{text}",
            colorbar=dict(title="r")
        ))
        fig.update_layout(template=TMPL, height=440, paper_bgcolor=CARD,
                          title="Correlación de Pearson",
                          font=dict(family="Inter,sans-serif"))
        return fig
    except Exception as e:
        print(f"[fig_corr] {e}"); return empty_fig()

def cramers_v(x, y_col):
    cm_   = pd.crosstab(x, y_col)
    chi2  = chi2_contingency(cm_)[0]
    n     = cm_.sum().sum()
    r, k  = cm_.shape
    denom = min(r-1, k-1)
    if denom == 0: return 0.0
    return float(np.sqrt((chi2/n) / denom))

def fig_cramers():
    try:
        cats = CATEGORICAL_COLS + ['intensidad_label']
        mat  = [[cramers_v(df[c1], df[c2]) for c2 in cats] for c1 in cats]
        text = [[f"{v:.2f}" for v in row] for row in mat]
        fig  = go.Figure(go.Heatmap(
            z=mat, x=cats, y=cats, colorscale='Viridis',
            zmin=0, zmax=1, text=text, texttemplate="%{text}",
            colorbar=dict(title="V")
        ))
        fig.update_layout(template=TMPL, height=440, paper_bgcolor=CARD,
                          title="V de Cramér — Categóricas + Target",
                          font=dict(family="Inter,sans-serif"))
        return fig
    except Exception as e:
        print(f"[fig_cramers] {e}"); return empty_fig()

def fig_cat(col):
    try:
        ct  = pd.crosstab(df[col], df[TARGET], normalize='index') * 100
        fig = go.Figure()
        for cls in [1,2,3]:
            if cls in ct.columns:
                fig.add_trace(go.Bar(
                    x=ct.index.tolist(),
                    y=ct[cls].values.tolist(),
                    name=INTENSIDAD_MAP[cls],
                    marker_color=COLORS_INT[cls]
                ))
        fig.update_layout(template=TMPL, barmode='stack', height=380,
                          paper_bgcolor=CARD, plot_bgcolor=CARD,
                          title=f"Distribución Condicional (%) — {col}",
                          yaxis_title="%", font=dict(family="Inter,sans-serif"))
        return fig
    except Exception as e:
        print(f"[fig_cat] {e}"); return empty_fig()

def fig_outliers():
    try:
        z     = np.abs(stats.zscore(df[NUMERIC_COLS]))
        out_z = (z > 3).sum(axis=0)
        Q1, Q3 = df[NUMERIC_COLS].quantile(.25), df[NUMERIC_COLS].quantile(.75)
        IQR = Q3 - Q1
        out_iqr = ((df[NUMERIC_COLS] < Q1-1.5*IQR) | (df[NUMERIC_COLS] > Q3+1.5*IQR)).sum()
        fig = make_subplots(rows=1, cols=2, subplot_titles=["Z-score |z|>3","IQR ±1.5×IQR"])
        fig.add_trace(go.Bar(x=NUMERIC_COLS, y=out_z.tolist(), marker_color=RED,
                             text=out_z.tolist(), textposition='outside', showlegend=False), row=1, col=1)
        fig.add_trace(go.Bar(x=NUMERIC_COLS, y=out_iqr.tolist(), marker_color='#a78bfa',
                             text=out_iqr.tolist(), textposition='outside', showlegend=False), row=1, col=2)
        fig.update_layout(template=TMPL, height=380, paper_bgcolor=CARD, plot_bgcolor=CARD,
                          title="Detección de Outliers", font=dict(family="Inter,sans-serif"))
        return fig
    except Exception as e:
        print(f"[fig_outliers] {e}"); return empty_fig()

def fig_importance():
    try:
        rf  = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_scaled, y)
        imp  = rf.feature_importances_.tolist()
        feat = NUMERIC_COLS + CATEGORICAL_COLS
        pairs = sorted(zip(feat, imp), key=lambda x: x[1], reverse=True)
        names = [p[0] for p in pairs]; vals = [p[1] for p in pairs]
        fig = go.Figure(go.Bar(
            x=names, y=vals,
            marker=dict(color=vals, colorscale='Plasma', showscale=True,
                        colorbar=dict(title="Importance")),
            text=[f"{v:.3f}" for v in vals], textposition='outside'
        ))
        fig.update_layout(template=TMPL, height=420, paper_bgcolor=CARD, plot_bgcolor=CARD,
                          title="Importancia de Variables (Random Forest)",
                          yaxis_title="Gini Importance", font=dict(family="Inter,sans-serif"))
        return fig
    except Exception as e:
        print(f"[fig_importance] {e}"); return empty_fig()

def fig_series():
    try:
        fig = go.Figure()
        for cls in [1,2,3]:
            ix = df[df[TARGET]==cls].index.tolist()
            fig.add_trace(go.Scatter(
                x=ix, y=[cls]*len(ix), mode='markers',
                name=INTENSIDAD_MAP[cls],
                marker=dict(color=COLORS_INT[cls], size=7, opacity=0.7)
            ))
        fig.update_layout(template=TMPL, height=320, paper_bgcolor=CARD, plot_bgcolor=CARD,
                          title="Serie de Observaciones – Intensidad",
                          yaxis=dict(tickvals=[1,2,3], ticktext=["Baja","Media","Optima"]),
                          font=dict(family="Inter,sans-serif"))
        return fig
    except Exception as e:
        print(f"[fig_series] {e}"); return empty_fig()

# ── Clasificación ─────────────────────────────────────────────────────────────

def fig_cm(name):
    """Confusion matrix con go.Heatmap + anotaciones manuales (sin figure_factory)."""
    try:
        cm     = np.array(clf_results[name]['cm'])
        labels = ["Baja", "Media", "Optima"]
        n      = cm.shape[0]

        # Normalización para color, valores reales para texto
        cm_norm = cm.astype(float) / (cm.sum() + 1e-9)

        annotations = []
        for i in range(n):
            for j in range(n):
                annotations.append(dict(
                    x=j, y=i,
                    text=f"<b>{cm[i,j]}</b>",
                    xref="x", yref="y",
                    showarrow=False,
                    font=dict(color="white" if cm_norm[i,j] < 0.5 else "black", size=16)
                ))

        fig = go.Figure(go.Heatmap(
            z=cm.tolist(),
            x=labels,
            y=labels,
            colorscale=[[0,"#0a1628"],[0.5,"#2563eb"],[1.0,"#60a5fa"]],
            showscale=True,
            colorbar=dict(title="N")
        ))
        fig.update_layout(
            annotations=annotations,
            template=TMPL,
            height=440,
            paper_bgcolor=CARD,
            plot_bgcolor=CARD,
            title=f"Matriz de Confusión — {name}",
            xaxis=dict(title="Predicho", tickvals=list(range(n)), ticktext=labels),
            yaxis=dict(title="Real",     tickvals=list(range(n)), ticktext=labels, autorange='reversed'),
            font=dict(family="Inter,sans-serif")
        )
        return fig
    except Exception as e:
        print(f"[fig_cm] {e}"); traceback.print_exc(); return empty_fig(f"Error CM: {e}")

def fig_roc(name):
    try:
        yprob  = np.array(clf_results[name]['y_prob'])
        y_bin  = label_binarize(y_test, classes=[1,2,3])
        cnames = ["Baja","Media","Optima"]
        ccolors= [RED, ORANGE, GREEN]
        fig    = go.Figure()
        for i,(cn,cc) in enumerate(zip(cnames, ccolors)):
            try:
                fpr, tpr, _ = roc_curve(y_bin[:,i], yprob[:,i])
                auc = roc_auc_score(y_bin[:,i], yprob[:,i])
                fig.add_trace(go.Scatter(
                    x=fpr.tolist(), y=tpr.tolist(), mode='lines',
                    name=f"{cn}  AUC={auc:.3f}",
                    line=dict(color=cc, width=2.5)
                ))
            except Exception as ei:
                print(f"  ROC class {i}: {ei}")
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines',
                                 line=dict(color='gray', dash='dash'), name='Azar'))
        fig.update_layout(template=TMPL, height=440, paper_bgcolor=CARD, plot_bgcolor=CARD,
                          title=f"Curvas ROC (OvR) — {name}",
                          xaxis_title="FPR (1-Especificidad)", yaxis_title="TPR (Recall)",
                          font=dict(family="Inter,sans-serif"))
        return fig
    except Exception as e:
        print(f"[fig_roc] {e}"); return empty_fig(f"Error ROC: {e}")

def fig_radar(name):
    try:
        r    = clf_results[name]
        cats = ['Precision','Recall','Accuracy','F1-Score','AUC']
        vals = [r['precision'], r['recall'], r['accuracy'], r['f1'], r['auc']]
        fig  = go.Figure(go.Scatterpolar(
            r  = vals + [vals[0]],
            theta = cats + [cats[0]],
            fill='toself',
            fillcolor=f"{ACCENT}33",
            line=dict(color=ACCENT, width=2.5),
            name=name
        ))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0,1],
                                       tickfont=dict(color='#9ca3af'),
                                       gridcolor='#1e2845'),
                       angularaxis=dict(gridcolor='#1e2845')),
            template=TMPL, height=440, paper_bgcolor=CARD,
            title=f"Radar de Métricas — {name}",
            font=dict(family="Inter,sans-serif")
        )
        return fig
    except Exception as e:
        print(f"[fig_radar] {e}"); return empty_fig(f"Error Radar: {e}")

def fig_clf_compare():
    try:
        metrics = ['precision','recall','accuracy','f1','auc']
        labels  = ['Precision','Recall','Accuracy','F1','AUC']
        palette = [ACCENT, GREEN, ORANGE, RED, '#a78bfa']
        fig     = go.Figure()
        for mk, ml, col in zip(metrics, labels, palette):
            fig.add_trace(go.Bar(
                name=ml, x=clf_list,
                y=[clf_results[m][mk] for m in clf_list],
                marker_color=col
            ))
        fig.update_layout(template=TMPL, barmode='group', height=440,
                          paper_bgcolor=CARD, plot_bgcolor=CARD,
                          title="Comparación de Métricas — Todos los Modelos",
                          yaxis=dict(range=[0,1.08], title="Score"),
                          font=dict(family="Inter,sans-serif"))
        return fig
    except Exception as e:
        print(f"[fig_clf_compare] {e}"); return empty_fig()

# ── Regresión ─────────────────────────────────────────────────────────────────

def fig_pred_real(name):
    try:
        r   = reg_results[name]
        yt  = r['y_test']
        yp  = r['y_pred']
        n   = len(yt)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(range(n)), y=yt, mode='lines+markers',
                                 name='Real', line=dict(color=GREEN, width=2),
                                 marker=dict(size=5)))
        fig.add_trace(go.Scatter(x=list(range(n)), y=yp, mode='lines+markers',
                                 name='Predicho', line=dict(color=RED, width=2, dash='dash'),
                                 marker=dict(size=5)))
        fig.update_layout(template=TMPL, height=400, paper_bgcolor=CARD, plot_bgcolor=CARD,
                          title=f"Real vs Predicho — {name}",
                          xaxis_title="Obs (test)", yaxis_title="Intensidad",
                          yaxis=dict(tickvals=[1,2,3]),
                          font=dict(family="Inter,sans-serif"))
        return fig
    except Exception as e:
        print(f"[fig_pred_real] {e}"); return empty_fig()

def fig_acf(name):
    try:
        r    = reg_results[name]
        acfv = r['acf_vals']
        resid= r['residuals']
        n    = len(resid)
        ci   = 1.96 / np.sqrt(n)
        lags = list(range(len(acfv)))
        fig  = go.Figure()
        for lag in lags[1:]:
            color = RED if abs(acfv[lag]) > ci else ACCENT
            fig.add_trace(go.Scatter(x=[lag,lag], y=[0, acfv[lag]], mode='lines',
                                     line=dict(color=color, width=3), showlegend=False))
        fig.add_trace(go.Scatter(x=lags[1:], y=acfv[1:], mode='markers',
                                 marker=dict(color=ACCENT, size=7), name='ACF'))
        fig.add_hline(y= ci, line_dash='dash', line_color=RED)
        fig.add_hline(y=-ci, line_dash='dash', line_color=RED)
        fig.add_hline(y=0, line_color='gray')
        fig.update_layout(template=TMPL, height=400, paper_bgcolor=CARD, plot_bgcolor=CARD,
                          title=f"ACF Residuos — {name}  |  Ljung-Box p={r['lb_pval']:.4f}",
                          xaxis_title="Lag", yaxis_title="Autocorrelación",
                          font=dict(family="Inter,sans-serif"))
        return fig
    except Exception as e:
        print(f"[fig_acf] {e}"); return empty_fig()

def fig_resid_hist(name):
    try:
        r     = reg_results[name]
        resid = np.array(r['residuals'])
        mu, sig = float(resid.mean()), float(resid.std())
        xr = np.linspace(resid.min(), resid.max(), 200).tolist()
        yr = stats.norm.pdf(xr, mu, sig).tolist()
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=resid.tolist(), histnorm='probability density',
                                   marker_color=ACCENT, opacity=0.75, nbinsx=20, name='Residuos'))
        fig.add_trace(go.Scatter(x=xr, y=yr, mode='lines',
                                 line=dict(color=RED, width=2.5, dash='dash'),
                                 name='Normal teórica'))
        fig.update_layout(template=TMPL, height=400, paper_bgcolor=CARD, plot_bgcolor=CARD,
                          title=f"Histograma Residuos — {name}  |  JB p={r['jb_pval']:.4f}",
                          xaxis_title="Residuo", yaxis_title="Densidad",
                          font=dict(family="Inter,sans-serif"))
        return fig
    except Exception as e:
        print(f"[fig_resid_hist] {e}"); return empty_fig()

def fig_resid_scatter(name):
    try:
        r = reg_results[name]
        fig = go.Figure(go.Scatter(
            x=r['y_pred'], y=r['residuals'], mode='markers',
            marker=dict(color=ACCENT, size=7, opacity=0.7), name='Residuos'
        ))
        fig.add_hline(y=0, line_color=RED, line_dash='dash')
        fig.update_layout(template=TMPL, height=400, paper_bgcolor=CARD, plot_bgcolor=CARD,
                          title=f"Residuos vs Ajustados — {name}",
                          xaxis_title="Valores Predichos", yaxis_title="Residuo",
                          font=dict(family="Inter,sans-serif"))
        return fig
    except Exception as e:
        print(f"[fig_resid_scatter] {e}"); return empty_fig()

# Tablas
desc = df[NUMERIC_COLS].describe().T
desc['IQR'] = desc['75%'] - desc['25%']
desc['CV%'] = (desc['std'] / desc['mean'] * 100).round(2)
desc = desc[['count','mean','std','min','25%','50%','75%','max','IQR','CV%']].round(3)
desc = desc.reset_index().rename(columns={'index':'Variable'})

def clf_table():
    return [{'Modelo':n,'Precision':f"{r['precision']:.4f}",'Recall':f"{r['recall']:.4f}",
             'Accuracy':f"{r['accuracy']:.4f}",'F1-Score':f"{r['f1']:.4f}",'AUC':f"{r['auc']:.4f}"}
            for n,r in clf_results.items()]

def reg_table():
    return [{'Modelo':n,'MAPE (%)':f"{r['mape']:.2f}",'RMSE':f"{r['rmse']:.4f}",
             'R2':f"{r['r2']:.4f}",'Ljung-Box p':f"{r['lb_pval']:.4f}",
             'Jarque-Bera p':f"{r['jb_pval']:.4f}"}
            for n,r in reg_results.items()]

# =============================================================================
# CSS — radio como botones + dropdown fix
# =============================================================================
CSS = f"""
* {{ box-sizing: border-box; }}
body {{ background-color:{BG}!important; font-family:'Inter',sans-serif; margin:0; padding:0; }}

/* ── DROPDOWN ── */
.Select {{ position:relative; z-index:1000; }}
.Select-control {{
    background-color:{CARD2}!important; border:1px solid #374151!important;
    border-radius:8px!important; color:white!important; min-height:40px!important;
}}
.Select-control:hover {{ border-color:{ACCENT}!important; }}
.Select.is-open {{ z-index:9999; }}
.Select.is-open .Select-control {{ border-color:{ACCENT}!important; border-bottom-left-radius:0!important; border-bottom-right-radius:0!important; }}
.Select-menu-outer {{
    background-color:{CARD2}!important; border:1px solid {ACCENT}!important;
    border-top:none!important; border-bottom-left-radius:8px!important;
    border-bottom-right-radius:8px!important;
    z-index:9999!important; position:absolute!important;
    max-height:300px!important; overflow-y:auto!important;
    box-shadow:0 12px 40px rgba(0,0,0,0.8)!important;
}}
.Select-option {{ background-color:{CARD2}!important; color:#e5e7eb!important; padding:10px 14px!important; cursor:pointer!important; }}
.Select-option:hover, .Select-option.is-focused {{ background-color:{ACCENT}44!important; color:white!important; }}
.Select-option.is-selected {{ background-color:{ACCENT}!important; color:white!important; font-weight:700!important; }}
.Select-value-label {{ color:white!important; }}
.Select-placeholder {{ color:#6b7280!important; }}
.Select-arrow {{ border-top-color:#9ca3af!important; }}

/* ── RADIO COMO BOTONES ── */
.radio-btns .form-check {{ display:inline-block!important; margin:3px!important; padding:0!important; }}
.radio-btns .form-check-input {{ display:none!important; }}
.radio-btns .form-check-label {{
    display:inline-block!important; cursor:pointer!important;
    padding:9px 18px!important; border-radius:8px!important;
    border:1px solid {ACCENT}!important; font-weight:700!important;
    font-size:13px!important; transition:all 0.15s!important;
    background:transparent!important; color:#9ca3af!important;
    user-select:none!important;
}}
.radio-btns .form-check-label:hover {{ color:white!important; background:{ACCENT}22!important; }}
.radio-btns .form-check-input:checked + .form-check-label {{
    background:{ACCENT}!important; color:white!important;
}}

/* ── TABS ── */
.dash-tab {{
    background:{CARD}!important; color:#6b7280!important;
    border:none!important; border-bottom:2px solid transparent!important;
    padding:14px 26px!important; font-weight:600!important; font-size:14px!important;
}}
.dash-tab--selected {{ background:{CARD2}!important; color:white!important; border-bottom:2px solid {ACCENT}!important; }}
.dash-tabs {{ background:{CARD}!important; border-bottom:1px solid #1e2845!important; }}
::-webkit-scrollbar {{ width:6px; height:6px; }}
::-webkit-scrollbar-track {{ background:{BG}; }}
::-webkit-scrollbar-thumb {{ background:#374151; border-radius:3px; }}
"""

# =============================================================================
# LAYOUTS
# =============================================================================

layout_eda = dbc.Container([

    html.Div([
        section_title("1. Introducción y Contexto"),
        dbc.Row([
            dbc.Col(html.P([
                html.Strong("Objetivo: "),
                "Caracterizar el comportamiento de la calidad de señal (",
                html.Code("intensidad"), ": 1=Baja · 2=Media · 3=Optima) en función de ",
                "10 variables físicas y ambientales. Se identifican patrones, correlaciones y anomalías."
            ], style={"color":"#d1d5db","lineHeight":"1.9","fontSize":"14px"}), md=9),
            dbc.Col(kpi("Clase dominante","52%",ORANGE,"Clase 2-Media"), md=3),
        ])
    ], style=STYLE_CARD),

    html.Div([
        section_title("2. Inspección General"),
        dbc.Row([
            dbc.Col([html.P("Primeras 5 obs",style={"color":"#6b7280","fontSize":"12px"}),
                     mk_table(df.head(5).to_dict('records'),
                              [c for c in df.columns if c!='intensidad_label'])], md=6),
            dbc.Col([html.P("Últimas 5 obs",style={"color":"#6b7280","fontSize":"12px"}),
                     mk_table(df.tail(5).to_dict('records'),
                              [c for c in df.columns if c!='intensidad_label'])], md=6),
        ]),
        html.Div(style={"height":"14px"}),
        dcc.Graph(id='fig-series', figure=fig_series()),
    ], style=STYLE_CARD),

    html.Div([
        section_title("3. Estadísticas Descriptivas"),
        mk_table(desc.to_dict('records'), desc.columns.tolist())
    ], style=STYLE_CARD),

    html.Div([
        section_title("4. Balance de Clases"),
        dcc.Graph(id='fig-balance', figure=fig_class_balance())
    ], style=STYLE_CARD),

    html.Div([
        section_title("5. Distribuciones de Variables Numéricas"),
        dbc.Row([
            dbc.Col([
                html.Label("Variable:", style={"color":"#9ca3af","fontSize":"12px","fontWeight":"600"}),
                dd_sel('eda-var', NUMERIC_COLS, NUMERIC_COLS[0]),
            ], md=4),
            dbc.Col([
                html.Label("Tipo de gráfico:", style={"color":"#9ca3af","fontSize":"12px","fontWeight":"600"}),
                radio_sel('eda-chart-type', ['Histograma','Boxplot','Violin'], 'Histograma'),
            ], md=8),
        ]),
        dcc.Graph(id='eda-dist-fig'),
    ], style=STYLE_CARD),

    html.Div([
        section_title("6. Análisis de Dispersión — Selector de Ejes"),
        dbc.Row([
            dbc.Col([
                html.Label("Eje X:", style={"color":"#9ca3af","fontSize":"12px","fontWeight":"600"}),
                dd_sel('scatter-x', NUMERIC_COLS, NUMERIC_COLS[0]),
            ], md=4),
            dbc.Col([
                html.Label("Eje Y:", style={"color":"#9ca3af","fontSize":"12px","fontWeight":"600"}),
                dd_sel('scatter-y', NUMERIC_COLS, NUMERIC_COLS[1]),
            ], md=4),
        ]),
        dcc.Graph(id='eda-scatter-fig'),
    ], style=STYLE_CARD),

    html.Div([
        section_title("7. Variables Categóricas vs Target"),
        html.Label("Variable:", style={"color":"#9ca3af","fontSize":"12px","fontWeight":"600"}),
        radio_sel('cat-radio', CATEGORICAL_COLS, CATEGORICAL_COLS[0]),
        dcc.Graph(id='cat-fig'),
    ], style=STYLE_CARD),

    html.Div([
        section_title("8. Análisis de Correlaciones"),
        dbc.Row([
            dbc.Col(dcc.Graph(id='fig-corr',    figure=fig_corr()),    md=6),
            dbc.Col(dcc.Graph(id='fig-cramers', figure=fig_cramers()), md=6),
        ])
    ], style=STYLE_CARD),

    html.Div([
        section_title("9. Detección de Valores Atípicos"),
        dcc.Graph(id='fig-outliers', figure=fig_outliers()),
        html.P([html.Strong("Z-score (|z|>3)"), " y ", html.Strong("IQR de Tukey (±1.5×IQR)"),
                ". ", html.Code("canal_interferencia"), " y ",
                html.Code("potencia_transmision_dbm"), " concentran la mayor densidad de outliers."],
               style={"color":"#9ca3af","fontSize":"13px","marginTop":"8px"})
    ], style=STYLE_CARD),

    html.Div([
        section_title("10. Importancia de Variables — Random Forest (Proxy EDA)"),
        dcc.Graph(id='fig-importance', figure=fig_importance()),
    ], style=STYLE_CARD),

], fluid=True, style={"backgroundColor":BG,"padding":"28px"})

# ─────────────────────────────────────────────────────────────────────────────
layout_clf = dbc.Container([

    html.Div([
        section_title("Métrica de Negocio: Recall"),
        html.P([
            "Clasificar señal ", html.Strong("Baja como Media/Óptima (FN)"),
            " provoca fallos de enlace. ",
            html.Strong("Recall (weighted)"), " penaliza ese error directamente. ",
            "AUC-ROC (macro OvR) mide la capacidad discriminante global."
        ], style={"color":"#d1d5db","lineHeight":"1.9","fontSize":"14px"})
    ], style=STYLE_CARD),

    html.Div([
        section_title("Tabla Comparativa — Todos los Modelos"),
        mk_table(clf_table(), ['Modelo','Precision','Recall','Accuracy','F1-Score','AUC'])
    ], style=STYLE_CARD),

    html.Div([
        section_title("Comparación Visual de Métricas"),
        dcc.Graph(id='fig-clf-compare', figure=fig_clf_compare())
    ], style=STYLE_CARD),

    html.Div([
        section_title("Exploración Detallada por Modelo"),
        html.Label("Selecciona modelo:", style={"color":"#9ca3af","fontSize":"12px","fontWeight":"600"}),
        radio_sel('clf-radio', clf_list, clf_list[0]),
        dbc.Row([
            dbc.Col(dcc.Graph(id='clf-cm-fig'),  md=6),
            dbc.Col(dcc.Graph(id='clf-roc-fig'), md=6),
        ]),
        dcc.Graph(id='clf-radar-fig'),
    ], style=STYLE_CARD),

], fluid=True, style={"backgroundColor":BG,"padding":"28px"})

# ─────────────────────────────────────────────────────────────────────────────
layout_reg = dbc.Container([

    html.Div([
        section_title("Nota Metodológica"),
        html.P([
            html.Code("intensidad"), " tratada como continua (1,2,3). ",
            html.Strong("Ljung-Box"), " (H₀: no autocorrelación) y ",
            html.Strong("Jarque-Bera"), " (H₀: normalidad). ",
            "p > 0.05 ⟹ no se rechaza H₀. Barras rojas en ACF = lags significativos."
        ], style={"color":"#d1d5db","lineHeight":"1.9","fontSize":"14px"})
    ], style=STYLE_CARD),

    html.Div([
        section_title("Tabla de Métricas — Regresión"),
        mk_table(reg_table(), ['Modelo','MAPE (%)','RMSE','R2','Ljung-Box p','Jarque-Bera p'])
    ], style=STYLE_CARD),

    html.Div([
        section_title("Análisis Detallado por Modelo"),
        html.Label("Selecciona modelo:", style={"color":"#9ca3af","fontSize":"12px","fontWeight":"600"}),
        radio_sel('reg-radio', reg_list, reg_list[0]),
        dcc.Graph(id='reg-pred-fig'),
        dbc.Row([
            dbc.Col(dcc.Graph(id='reg-acf-fig'),  md=6),
            dbc.Col(dcc.Graph(id='reg-hist-fig'), md=6),
        ]),
        dcc.Graph(id='reg-scatter-fig'),
    ], style=STYLE_CARD),

], fluid=True, style={"backgroundColor":BG,"padding":"28px"})

# =============================================================================
# APP
# =============================================================================
app = dash.Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.CYBORG,
        "https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap"
    ],
    suppress_callback_exceptions=True
)
app.title = "Calidad de Señal"
app.index_string = f"""<!DOCTYPE html>
<html>
<head>{{%metas%}}<title>{{%title%}}</title>{{%favicon%}}{{%css%}}
<style>{CSS}</style>
</head>
<body>{{%app_entry%}}<footer>{{%config%}}{{%scripts%}}{{%renderer%}}</footer>
</body>
</html>"""

header = html.Div([
    dbc.Row([
        dbc.Col([
            html.Span("📡 ", style={"fontSize":"32px"}),
            html.Span("Análisis de Calidad de Señal",
                      style={"color":"white","fontWeight":"800","fontSize":"22px","verticalAlign":"middle"}),
            html.Br(),
            html.Span("EDA · Clasificación · Regresión Ordinal  |  N=200 · 10 variables · 3 clases",
                      style={"color":ACCENT,"fontSize":"13px"}),
        ], md=7),
        dbc.Col([
            html.Div([
                kpi("Obs","200",GREEN),
                kpi("Features","10",ACCENT),
                kpi("Clases","3","#a78bfa"),
                kpi("Nulos","0",GREEN,"Sin missing"),
            ], style={"display":"flex","gap":"8px"})
        ], md=5)
    ], align="center")
], style={"background":f"linear-gradient(135deg,{CARD} 0%,{BG} 100%)",
           "padding":"22px 34px","borderBottom":f"2px solid {ACCENT}44"})

app.layout = html.Div([
    header,
    dcc.Tabs(id='main-tabs', value='eda', children=[
        dcc.Tab(label='📊  EDA',          value='eda',
                className='dash-tab', selected_className='dash-tab--selected'),
        dcc.Tab(label='🎯  Clasificación', value='clf',
                className='dash-tab', selected_className='dash-tab--selected'),
        dcc.Tab(label='📈  Regresión',     value='reg',
                className='dash-tab', selected_className='dash-tab--selected'),
    ], className='dash-tabs'),

    # Pre-renderizados — visibilidad por CSS (evita re-creación de componentes)
    html.Div(layout_eda, id='tab-eda', style={"display":"block"}),
    html.Div(layout_clf, id='tab-clf', style={"display":"none"}),
    html.Div(layout_reg, id='tab-reg', style={"display":"none"}),

], style={"backgroundColor":BG,"minHeight":"100vh"})

# =============================================================================
# CALLBACKS
# =============================================================================

@app.callback(
    Output('tab-eda','style'), Output('tab-clf','style'), Output('tab-reg','style'),
    Input('main-tabs','value')
)
def toggle_tabs(tab):
    show = {"display":"block"}; hide = {"display":"none"}
    return (show if tab=='eda' else hide,
            show if tab=='clf' else hide,
            show if tab=='reg' else hide)

@app.callback(Output('eda-dist-fig','figure'),
              Input('eda-var','value'), Input('eda-chart-type','value'))
def cb_dist(variable, chart_type):
    return fig_dist(variable, chart_type)

@app.callback(Output('eda-scatter-fig','figure'),
              Input('scatter-x','value'), Input('scatter-y','value'))
def cb_scatter(xc, yc):
    return fig_scatter(xc, yc)

@app.callback(Output('cat-fig','figure'), Input('cat-radio','value'))
def cb_cat(col):
    return fig_cat(col)

@app.callback(
    Output('clf-cm-fig','figure'),
    Output('clf-roc-fig','figure'),
    Output('clf-radar-fig','figure'),
    Input('clf-radio','value')
)
def cb_clf(model):
    return fig_cm(model), fig_roc(model), fig_radar(model)

@app.callback(
    Output('reg-pred-fig','figure'),
    Output('reg-acf-fig','figure'),
    Output('reg-hist-fig','figure'),
    Output('reg-scatter-fig','figure'),
    Input('reg-radio','value')
)
def cb_reg(model):
    return fig_pred_real(model), fig_acf(model), fig_resid_hist(model), fig_resid_scatter(model)

# =============================================================================
if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=8050)

# =============================================================================
# Exponer servidor Flask para Gunicorn (Render / Docker)
server = app.server
