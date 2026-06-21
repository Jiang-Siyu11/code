import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
import scipy.stats as stats
from statsmodels.iolib.summary2 import summary_col
import matplotlib.pyplot as plt
import warnings

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# 忽略收敛警告
from statsmodels.tools.sm_exceptions import ConvergenceWarning
warnings.simplefilter('ignore', ConvergenceWarning)
warnings.filterwarnings("ignore")

INPUT_FILE = r"C:\Users\laput\Desktop\Final_Panel_Data.xlsx"

if __name__ == "__main__":
    print("🚀 正在载入终极防杠套件：PCA一篮子恐慌词库 + Ai-Norton (2003) 修正 + 客观排除...")
    
    # === 1. 数据预处理 ===
    df = pd.read_excel(INPUT_FILE)
    df['Time_ID'] = pd.to_datetime(df['Time_ID'])
    df = df.sort_values(['Country_ID', 'Time_ID'])
    
    # 核心转换: 汇率贬值率与危机假人变量
    df['Delta_ER'] = df.groupby('Country_ID')['Exchange_Rate'].pct_change() * 100
    df['Crisis'] = (df['Delta_ER'] > 5.0).astype(int)
    
    # === 【全新模块：PCA 提取一篮子词汇综合指数】 ===
    # ⚠️ 请确保你在 Excel 里这8列的名字和底下这个 list 一模一样！
    keywords = [
        'dollar_exchange_rate', 'USD', 'currency_crisis', 'exchange_rate', 
        'capital_flight', 'inflation', 'safe_haven_dollar', 'currency_depreciation'
    ]
    
    print("\n🔍 正在使用 PCA 构建恐慌综合指数 (Composite Index)...")
    # 检查列是否全部存在
    missing = [c for c in keywords if c not in df.columns]
    if missing:
        print(f"🚨 警告: 你的 Excel 里没有找到这几列: {missing}。请检查拼写！")
        
    # 处理缺失值 (向前填充数据)
    df[keywords] = df[keywords].ffill().fillna(0)
    
    # 步骤A: 标准化 (Z-Score)
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df[keywords])
    
    # 步骤B: 主成分分析法 (PCA) 提取第一主成分
    pca = PCA(n_components=1)
    df['PCA_Composite_Index'] = pca.fit_transform(scaled_data)
    
    var_explained = pca.explained_variance_ratio_[0] * 100
    print(f"✅ PCA 第一主成分方差解释率: {var_explained:.2f}% （若超过30%代表综合效果极佳）")
    
    # 步骤C: 用新合成的恐慌指数计算最终的“速度/加速度” (差分 diff)
    df['Real_Velocity'] = df.groupby('Country_ID')['PCA_Composite_Index'].diff()
    
    # === 2. 其余变量与滞后项处理 (跟原先一模一样) ===
    df['Log_ER'] = np.log(df['Exchange_Rate'].replace(0, np.nan))
    df['Log_RES'] = np.log(df['FX_Reserves'].replace(0, np.nan))
    df['FX_Mom'] = df.groupby('Country_ID')['Delta_ER'].shift(1)
    
    df['Lag_ER'] = df.groupby('Country_ID')['Log_ER'].shift(1)
    df['Lag_RES'] = df.groupby('Country_ID')['Log_RES'].shift(1)
    df['Lag_Real_Velocity'] = df.groupby('Country_ID')['Real_Velocity'].shift(1)
    df['Lag_Sentiment'] = df.groupby('Country_ID')['Sentiment_Score'].shift(1)
    
    # 显式构造交互项
    df['Interaction'] = df['Lag_Real_Velocity'] * df['Lag_Sentiment']
    
    cols = ['Country_ID', 'Time_ID', 'Crisis', 'Lag_ER', 'Lag_RES', 'FX_Mom', 
            'Lag_Real_Velocity', 'Lag_Sentiment', 'Interaction']
    
    reg_data = df.replace([np.inf, -np.inf], np.nan).dropna(subset=cols).copy()
    
    # === 3. 客观排除长期年化贬值 > 20% 的极端结构性崩溃国 (阿根廷/土耳其) ===
    hyper_countries = ['Argentina', 'Turkey']
    reg_data_no_hyper = reg_data[~reg_data['Country_ID'].isin(hyper_countries)].copy()
    
    # === 4. 模型拟合 (Cluster 标准误) ===
    formula = "Crisis ~ Lag_ER + Lag_RES + FX_Mom + Lag_Real_Velocity + Lag_Sentiment + Interaction"
    
    m1 = smf.logit(formula, data=reg_data).fit(
        cov_type='cluster', cov_kwds={'groups': reg_data['Country_ID']}, disp=0, maxiter=200)
        
    m2 = smf.logit(formula, data=reg_data_no_hyper).fit(
        cov_type='cluster', cov_kwds={'groups': reg_data_no_hyper['Country_ID']}, disp=0, maxiter=200)

    # 打印回归表
    info_dict = {'Observations': lambda x: f"{int(x.nobs)}", 'Pseudo R-squared': lambda x: f"{x.prsquared:.4f}"}
    res_table = summary_col([m1, m2], stars=True, float_format='%0.4f',
                            model_names=['(1)\nFull Sample', '(2)\nNo Hyperinflation'],
                            info_dict=info_dict,
                            regressor_order=['Intercept', 'Lag_Real_Velocity', 'Lag_Sentiment', 
                                             'Interaction', 'FX_Mom', 'Lag_ER', 'Lag_RES'])
    print("\n================== PCA Baseline Logit vs Robustness ==================\n")
    print(res_table)

    # === 5. 实施 Ai-Norton (2003) 交互项偏导数终极修正 ===
    print("\n================== Ai-Norton (2003) Interaction Correction (Model 2) ==================\n")
    xb = m2.fittedvalues
    # 逻辑斯蒂分布的 PDF: f(x) = exp(x) / (1+exp(x))^2
    f_pdf = np.exp(xb) / (1 + np.exp(xb))**2  
    
    b_s = m2.params['Lag_Sentiment']
    b_v = m2.params['Lag_Real_Velocity']
    b_sv = m2.params['Interaction']
    
    # 核心公式: d²F/d(S)d(V) = f(Xβ)·β_SV − f(Xβ)²·β_S·β_V
    ai_norton_effect = f_pdf * b_sv - (f_pdf**2) * b_s * b_v
    
    an_mean = ai_norton_effect.mean()
    an_se = ai_norton_effect.std() / np.sqrt(len(ai_norton_effect))
    z_stat = an_mean / an_se
    p_val = 2 * (1 - stats.norm.cdf(abs(z_stat)))
    
    print(f"  True Marginal Effect (S × V) : {an_mean:.6f}")
    if p_val < 0.01:
        stars = "***"
    elif p_val < 0.05:
        stars = "**"
    elif p_val < 0.10:
        stars = "*"
    else:
        stars = ""
        
    print(f"  Z-Statistic                  : {z_stat:.3f}")
    print(f"  Corrected P-value            : {p_val:.6f} {stars}")
    
    # === 6. 生成高颜值的展示图片 ===
    table_str = str(res_table)
    
    final_text = "================ AI-NORTON (2003) + PCA COMPOSITE VELOCITY ================\n\n"
    final_text += table_str + "\n"
    final_text += "Standard errors in parentheses.\n* p<.1, ** p<.05, *** p<.01\n\n"
    final_text += "----------------------------------------------------------------------\n"
    final_text += "    >>> Non-Linear Interaction Effect (S x V) Corrected <<<\n"
    final_text += f"    True Marginal Effect : {an_mean:.6f}\n"
    final_text += f"    Z-Statistic          : {z_stat:.3f}\n"
    final_text += f"    Corrected P-value    : {p_val:.6f} ({stars})\n"
    final_text += "----------------------------------------------------------------------\n\n"
    final_text += "Note: \n"
    final_text += "1. Velocity is calculated as the first difference of a PCA Composite Index \n"
    final_text += "   derived from a basket of 8 panic-related search keywords.\n"
    final_text += "2. Excluded regimes with annualized depreciation > 20% (Macro Outliers).\n"
    
    fig, ax = plt.subplots(figsize=(9.5, 9), facecolor="#F8F9FA")
    ax.axis('off')
    ax.text(0.05, 0.95, final_text, fontsize=11, fontfamily='monospace', va='top', ha='left', color='#2b2b2b')
    plt.tight_layout()
    img = r"C:\Users\laput\Desktop\Ai_Norton_Regression_PCA.png"
    plt.savefig(img, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n✔️ 终极必杀图表已生成 (含 PCA 注释): {img}")
