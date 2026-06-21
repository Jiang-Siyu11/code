import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# ================= 配置区域 =================
INPUT_EXCEL = r"C:\Users\laput\Desktop\News_Headlines_Sample.xlsx"
OUTPUT_EXCEL = r"C:\Users\laput\Desktop\News_Sentiment_Scored_Local.xlsx"
# ============================================

# 1. 自动下载 VADER 情感分析词典（只需下载一次）
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    print("🌍 正在下载本地 NLP 情感分析词典 (仅限第一次运行)...")
    nltk.download('vader_lexicon', quiet=True)

# 2. 初始化本地的情感分析器
sid = SentimentIntensityAnalyzer()

if __name__ == "__main__":
    print("🚀 开始加载 Excel 文件...")
    df = pd.read_excel(INPUT_EXCEL)
    
    scores = []
    print("🧠 开始使用本地 NLP 模型进行情绪打分...\n")
    
    for index, row in df.iterrows():
        country = row['Country_ID']
        time_id = row['Time_ID']
        news = row.get('Headlines', "No News Found")
        
        print(f"正在分析: {country} [{time_id}]", end=" ")
        
        # 规则：如果是空新闻，给中性分 0.0
        if not isinstance(news, str) or "No News Found" in news or "Error" in news:
            score = 0.0
        else:
            # 3. 核心算法：输出为连续变量 (范围从 -1.0 到 +1.0)
            # 包含negative (-1.0) 到positive (+1.0)
            score = sid.polarity_scores(news)['compound']
            
        print(f" -> 📊 得分: {score}")
        scores.append(score)
        
    # 4. 把得分作为新的一列合并入数据中
    df['Lag_VADER_Sentiment'] = scores
    
    # 导出文件
    df.to_excel(OUTPUT_EXCEL, index=False)
    print(f"\n🎉 完美收工！完全免费的本地情绪得分数据已保存至: {OUTPUT_EXCEL}")
