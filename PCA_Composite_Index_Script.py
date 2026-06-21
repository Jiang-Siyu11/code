import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def build_pca_velocity(df):
    """
    使用 PCA (主成分分析) 构建 Google Trends 综合恐慌指数 (Composite Index)
    """
    # 1. 定义你的 8 个恐慌关键词列名
    # 请确保这些列名与你下载的数据框(df)中的列名完全一致
    keywords = [
        'dollar_exchange_rate', 
        'USD', 
        'currency_crisis', 
        'exchange_rate', 
        'capital_flight', 
        'inflation', 
        'safe_haven_dollar', 
        'currency_depreciation'
    ]
    
    # ⚠️ 确保数据中没有缺失值，PCA不能处理 NaN
    # 这里我们用前值填充(ffill)，或者填充0
    df[keywords] = df[keywords].fillna(method='ffill').fillna(0)

    # 2. 标椎化 (Standardization) - 这是做 PCA 的绝对前提！
    # 因为不同词的搜索绝对量纲不同，必须先统一成均值为0，方差为1的标准正态分布
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df[keywords])
    
    # 3. 运行 PCA (只提取第一主成分 PC1)
    pca = PCA(n_components=1)
    # fit_transform 会计算这 8 个词的"最大共性波动规律"
    first_principal_component = pca.fit_transform(scaled_data)
    
    # 将提取出的综合指数赋值回原本的 Dataframe
    df['PCA_Composite_Index'] = first_principal_component
    
    # 可选：打印一下第一主成分解释了多少百分比的方差 (Variance Explained)
    # 这个数字如果在 30% - 60% 以上，说明这8个词确实存在强烈的“同频共振”
    print(f"PCA Variance Explained by PC1: {pca.explained_variance_ratio_[0]*100:.2f}%")
    
    # 4. === 核心：计算真正的爆发速度 (Real Velocity) ===
    # 按国家分组计算差分，代表复合恐慌指数的“月度加速度”
    df = df.sort_values(by=['Country_ID', 'Time_ID'])
    df['Real_Velocity'] = df.groupby('Country_ID')['PCA_Composite_Index'].diff()
    
    return df

# 使用示例:
# df = pd.read_excel('your_data.xlsx')
# df = build_pca_velocity(df)
