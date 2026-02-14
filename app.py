import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import joblib
import numpy as np

# ==========================================
# 0. 頁面設定 (更新為 HitRadar)
# ==========================================
st.set_page_config(
    page_title="HitRadar: 熱門單曲分析", 
    page_icon="🎧", 
    layout="wide"
)

# ==========================================
# 1. 資料處理與模型載入
# ==========================================
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('spotify_songs.csv')
    except:
        st.error("找不到 spotify_songs.csv，請確認檔案是否在同一目錄下。")
        return pd.DataFrame()
        
    df = df.dropna(subset=['track_name', 'track_artist'])
    
    # --- 關鍵優化：去重 (Deduplication) ---
    # 1. 先依照流行度排序 (確保保留最紅的版本)
    df = df.sort_values(by='track_popularity', ascending=False)
    # 2. 移除重複的歌名+歌手組合 (保留第一筆，也就是最紅的那筆)
    df = df.drop_duplicates(subset=['track_name', 'track_artist'])
    
    # 建立搜尋用的欄位: "歌名 - 歌手"
    df['search_label'] = df['track_name'] + " - " + df['track_artist']
    return df

@st.cache_resource
def load_model():
    try:
        return joblib.load('hit_predictor.pkl')
    except:
        return None

df = load_data()
model = load_model()
model_ready = True if model is not None else False

# ==========================================
# 2. 側邊欄 (HitRadar 控制台)
# ==========================================
st.sidebar.title("🎧 HitRadar")
st.sidebar.caption("熱門單曲分析與偵測系統")
st.sidebar.markdown("---")

# 確保資料載入成功才執行
if not df.empty:
    
    # ==========================
    # 搜尋/選擇主角 (Focus Track)
    # ==========================
    st.sidebar.header("🔍 搜尋歌曲")

    # A. 搜尋過濾器 (可選)
    filter_genre = st.sidebar.selectbox("篩選曲風 (可選)", ["全部 (All)"] + sorted(df['playlist_genre'].unique().tolist()))
    
    # B. 關鍵字搜尋
    search_text = st.sidebar.text_input("輸入歌名/歌手關鍵字", "")

    # C. 執行搜尋邏輯
    if filter_genre != "全部 (All)":
        candidates = df[df['playlist_genre'] == filter_genre]
    else:
        candidates = df

    if search_text:
        candidates = candidates[candidates['search_label'].str.contains(search_text, case=False, na=False)]
    
    # 顯示下拉選單 (限制數量避免卡死)
    if len(candidates) > 1000:
        st.sidebar.warning(f"⚠️ 找到 {len(candidates)} 首歌，僅顯示前 1000 首。")
        display_candidates = candidates.head(1000)
    else:
        display_candidates = candidates

    # 下拉選單
    if not display_candidates.empty:
        selected_song_label = st.sidebar.selectbox("👇 點此選擇歌曲", display_candidates['search_label'])
        selected_song_info = df[df['search_label'] == selected_song_label].iloc[0]
    else:
        st.sidebar.error("❌ 找不到符合的歌曲")
        selected_song_info = None

    # 設定當前特徵
    if selected_song_info is None:
        # 預設值 (如果沒選歌)
        current_features = {
            'danceability': 0.65, 'energy': 0.70, 'acousticness': 0.10, 
            'valence': 0.50, 'instrumentalness': 0.0, 'tempo': 120, 
            'duration_ms': 200000, 'loudness': -5.0, 'speechiness': 0.05, 'liveness': 0.15,
            'track_name': '未命名 Demo', 'track_artist': '未知歌手', 'track_popularity': 0,
            'playlist_genre': 'Pop' # 預設曲風
        }
    else:
        current_features = selected_song_info.to_dict()
        
    # --- 自動設定比較基準 (Auto-Benchmark) ---
    # 抓取這首歌的曲風，自動當作基準
    bench_genre = current_features['playlist_genre']
    benchmark_df = df[df['playlist_genre'] == bench_genre]
    market_label = f"{bench_genre} 市場"


# ==========================================
# 主畫面：HitRadar 分析報告
# ==========================================
st.title(f"📊 {current_features['track_name']} - 分析報告")

c_info1, c_info2, c_info3 = st.columns([2, 1, 1])
with c_info1:
    st.caption(f"🎤 歌手：{current_features['track_artist']}")
with c_info2:
    st.caption(f"🌍 自動對標：{market_label} 平均")
with c_info3:
    pop_score = current_features.get('track_popularity', 0)
    # 用顏色標示等級
    if pop_score > 80:
        st.caption(f"🔥 真實流行度：{pop_score} (S級)")
    elif pop_score > 50:
        st.caption(f"👍 真實流行度：{pop_score} (A級)")
    else:
        st.caption(f"⚠️ 真實流行度：{pop_score} (偏低)")

st.markdown("---")

# 建立分頁
tab1, tab2 = st.tabs(["⚔️ 特徵雷達與差異化 (Feature DNA)", "💰 商業潛力預測 (AI Prediction)"])

# ==========================================
# Tab 1: 特徵雷達 (單曲 vs 市場)
# ==========================================
with tab1:
    col_radar, col_insight = st.columns([1, 1])
    
    with col_radar:
        st.markdown("#### 1. 特徵指紋雷達圖 (HitRadar)")
        st.caption("分析：這首歌的形狀 (紅線) 跟市場平均 (灰線) 差在哪裡？")
        
        features = ['danceability', 'energy', 'acousticness', 'valence', 'instrumentalness']
        features_ch = ['舞動度', '能量', '原聲度', '情緒', '純樂器']
        
        # 單曲數值
        song_vals = [current_features[f] for f in features]
        # 市場平均數值
        market_mean = benchmark_df[features].mean().tolist()
        
        fig_radar = go.Figure()
        # 畫單曲
        fig_radar.add_trace(go.Scatterpolar(
            r=song_vals, theta=features_ch, fill='toself', 
            name=f"{current_features['track_name']}", line_color='#ff2b2b'
        ))
        # 畫市場平均
        fig_radar.add_trace(go.Scatterpolar(
            r=market_mean, theta=features_ch, 
            name=f'{market_label} 平均', line_color='#b3b3b3', line_dash='dot'
        ))
        
        fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])), showlegend=True, height=400)
        st.plotly_chart(fig_radar, use_container_width=True)

    with col_insight:
        st.markdown("#### 2. 差異化分析 (Why Unique?)")
        st.caption("Hit Song 通常不是「平均值」，而是有強烈的記憶點 (差異化)。")
        
        # 計算差異
        diffs = []
        for f, f_ch, s_val, m_val in zip(features, features_ch, song_vals, market_mean):
            diff = s_val - m_val
            diffs.append({'特徵': f_ch, '差異': diff, '數值': s_val})
            
        # 找出差異最大的特徵
        diffs.sort(key=lambda x: abs(x['差異']), reverse=True)
        top_diff = diffs[0]
        
        # 顯示最大的差異點
        st.metric(f"🚀 最大記憶點：{top_diff['特徵']}", f"{top_diff['數值']:.2f}", delta=f"{top_diff['差異']:.2f}")
        
        if top_diff['差異'] > 0:
            st.success(f"**強勢特徵：** 這首歌的 **{top_diff['特徵']}** 顯著高於市場平均。這代表它在這個維度上非常有特色，容易被聽眾記住！")
        else:
            st.info(f"**反向操作：** 這首歌的 **{top_diff['特徵']}** 顯著低於市場平均。這可能是一個刻意的「留白」策略 (例如：極簡編曲)，創造出獨特的氛圍。")
            
        st.markdown("---")
        st.markdown("**💡 洞察筆記：**")
        st.write("若雷達圖與灰線差異巨大，但 AI 預測為熱門，代表該曲具備「獨特性」而非「平庸性」。")

    st.markdown("---")
    st.markdown("#### 3. 市場落點分析 (Blue Ocean Strategy)")
    st.caption("紅星代表這首歌的位置。觀察它是在「主流紅海 (密集區)」還是「獨特藍海 (稀疏區)」。")
    
    # 隨機抽樣背景點
    plot_df = benchmark_df.sample(min(len(benchmark_df), 1000), random_state=42)
    
    fig_scatter = px.scatter(
        plot_df, x='valence', y='energy', color='track_popularity',
        color_continuous_scale='Greys', # 背景用灰色
        labels={'valence': '情緒 (0=悲傷, 1=快樂)', 'energy': '能量 (0=平靜, 1=激烈)'},
        height=400, opacity=0.3
    )
    
    # 加上主角紅星
    fig_scatter.add_trace(go.Scatter(
        x=[current_features['valence']], y=[current_features['energy']],
        mode='markers+text',
        marker=dict(color='red', size=20, symbol='star'),
        name=current_features['track_name'],
        text=[current_features['track_name']],
        textposition="top center"
    ))
    
    st.plotly_chart(fig_scatter, use_container_width=True)

# ==========================================
# Tab 2: 商業潛力預測
# ==========================================
with tab2:
    st.markdown("### 💰 AI 商業價值評估")
    st.caption("基於機器學習模型 (Random Forest) 預測")
    
    if not model_ready:
        st.error("⚠️ 請先執行 `train_model.py` 產生模型檔案！")
    else:
        # 準備預測特徵
        input_features = np.array([[
            current_features['danceability'], current_features['energy'], current_features['loudness'], 
            current_features['speechiness'], current_features['acousticness'], current_features['instrumentalness'], 
            current_features['liveness'], current_features['valence'], current_features['tempo'], current_features['duration_ms']
        ]])
        
        prob = model.predict_proba(input_features)[0][1] * 100
        
        col_res1, col_res2 = st.columns([1, 2])
        
        with col_res1:
            st.metric("🔥 Hit Song 機率", f"{prob:.1f}%")
            
            real_pop = current_features.get('track_popularity', 0)
            st.metric("📊 真實流行度 (驗證用)", f"{real_pop} 分", delta=f"{real_pop - prob:.1f}")
        
        with col_res2:
            st.markdown("#### 💡 資源分配建議")
            if prob >= 80:
                st.success("**💎 建議：Tier 1 頂級預算 (All-in)**\n\n具備超級熱門單曲的基因。建議投入全通路廣告、拍攝高規格 MV。")
            elif prob >= 50:
                st.info("**⚖️ 建議：Tier 2 重點預算 (Targeted)**\n\n潛力不錯，但需精準投放。建議集中資源在特定社群或歌單。")
            else:
                st.warning("**🌱 建議：Tier 3 測試預算 (Organic)**\n\n風險較高。建議先以 B-Side 發行，透過演算法自然觸及測試水溫。")

        st.markdown("---")
        st.markdown("#### 🎯 市場定位與受眾 (Targeting)")
        
        tags = []
        playlists = []
        
        # 簡單規則判斷
        if current_features['energy'] > 0.7 and current_features['tempo'] > 125:
            tags.append("🏋️ 健身/運動 (Workout)")
            playlists.append("Beast Mode, Motivation Mix")
        if current_features['danceability'] > 0.7 and current_features['valence'] > 0.6:
            tags.append("🎉 派對/夜店 (Party)")
            playlists.append("Party Hits, Friday Night")
        if current_features['acousticness'] > 0.7 and current_features['energy'] < 0.4:
            tags.append("☕ 咖啡廳/放鬆 (Chill)")
            playlists.append("Coffee Table Jazz, Acoustic Chill")
        if current_features['energy'] < 0.5 and current_features['valence'] < 0.4:
            tags.append("🌧️ 深夜/憂鬱 (Sad/Emo)")
            playlists.append("Sad Songs, Life Sucks")
            
        if not tags: tags.append("😐 通用流行 (General Pop)")
        if not playlists: playlists.append("Today's Top Hits")

        c1, c2 = st.columns(2)
        with c1:
            st.write("**🎯 適合受眾：**")
            for t in tags: st.write(f"- {t}")
        with c2:
            st.write("**🎧 建議投放歌單：**")
            for p in playlists: st.write(f"- *{p}*")