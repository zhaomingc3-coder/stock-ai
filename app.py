import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
from datetime import datetime
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

st.set_page_config(page_title="MiniMax 股票 AI", layout="wide")

# 高級優雅 CSS
st.markdown("""
<style>
    .main { background-color: #0a0e17; }
    h1 { font-weight: 600; letter-spacing: -1px; }
    .info-card {
        background-color: #1a2338;
        border-radius: 16px;
        padding: 24px;
        border: 1px solid #2a3550;
    }
    .report-box {
        background-color: #1a2338;
        border-radius: 16px;
        padding: 28px;
        border-left: 5px solid #00ff9d;
        line-height: 1.8;
    }
</style>
""", unsafe_allow_html=True)

st.title("🚀 MiniMax 股票 AI")
st.markdown("**專業 • 優雅 • 即時分析**")

# ====================== MiniMax 設定 ======================
llm = ChatOpenAI(
    model="MiniMax-M2.5",
    base_url="https://api.minimaxi.com/v1",
    api_key=os.getenv("MINIMAX_API_KEY"),
    temperature=0.65,
)

# 完整股票對照表
stock_map = {
    # 台股
    "台積電": "2330.TW", "TSMC": "2330.TW",
    "鴻海": "2317.TW", "聯發科": "2454.TW",
    "台達電": "2308.TW", "廣達": "2382.TW",
    # 港股
    "騰訊": "0700.HK", "阿里": "9988.HK",
    "快手": "1024.HK", "百度": "9888.HK",
    "嗶哩嗶哩": "9626.HK", "美團": "3690.HK",
    "泡泡瑪特": "9992.HK",
    # 华虹半导体 (正确代码 01347.HK)
    "華虹半導體": "01347.HK", "华虹半导体": "01347.HK",
    "01347": "01347.HK",
    # 智谱 (2513.HK)
    "智谱": "2513.HK", "智谱AI": "2513.HK",
    "2513": "2513.HK", "02513": "2513.HK",
    # 澜起科技 (科创板)
    "瀾起科技": "688008.SH", "澜起科技": "688008.SH", "688008": "688008.SH",
    # 美股
    "AAPL": "AAPL", "NVDA": "NVDA", "TSLA": "TSLA",
}

@st.cache_data(ttl=300)
def get_stock_data(symbol: str):
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="6mo")
        if hist.empty:
            return None, None, None

        # 計算均線
        hist['MA5'] = hist['Close'].rolling(window=5).mean()
        hist['MA20'] = hist['Close'].rolling(window=20).mean()
        hist['MA60'] = hist['Close'].rolling(window=60).mean()

        # 計算布林帶 (20日，2倍標準差)
        hist['BB_mid'] = hist['Close'].rolling(window=20).mean()
        bb_std = hist['Close'].rolling(window=20).std()
        hist['BB_upper'] = hist['BB_mid'] + 2 * bb_std
        hist['BB_lower'] = hist['BB_mid'] - 2 * bb_std

        # 計算相對強弱指數 (14日)
        delta = hist['Close'].diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        avg_gain = gain.rolling(window=14).mean()
        avg_loss = loss.rolling(window=14).mean()
        rs = avg_gain / avg_loss
        hist['RSI'] = 100 - (100 / (1 + rs))

        # 異同移動平均線 (MACD)
        exp12 = hist['Close'].ewm(span=12, adjust=False).mean()
        exp26 = hist['Close'].ewm(span=26, adjust=False).mean()
        dif = exp12 - exp26
        dea = dif.ewm(span=9, adjust=False).mean()

        current_cross = dif.iloc[-1] > dea.iloc[-1]
        prev_cross = dif.iloc[-2] > dea.iloc[-2]
        macd_signal = "🟢 金叉（看漲）" if current_cross and not prev_cross else \
                      "🔴 死叉（看跌）" if not current_cross and prev_cross else "持平"

        # 當前指標值
        current_price = hist['Close'].iloc[-1]
        current_rsi = hist['RSI'].iloc[-1]
        current_bb_pos = (current_price - hist['BB_lower'].iloc[-1]) / (hist['BB_upper'].iloc[-1] - hist['BB_lower'].iloc[-1]) if not pd.isna(hist['BB_lower'].iloc[-1]) else 0.5
        bb_status = "接近上軌 (可能超買)" if current_bb_pos > 0.8 else "接近下軌 (可能超賣)" if current_bb_pos < 0.2 else "中軌附近"

        data = {
            "symbol": symbol,
            "name": ticker.info.get('longName') or ticker.info.get('shortName') or "未知公司",
            "price": round(current_price, 2),
            "change_pct": round((hist['Close'].iloc[-1] - hist['Close'].iloc[-2]) / hist['Close'].iloc[-2] * 100, 2),
            "rsi": round(current_rsi, 1),
            "bb_status": bb_status,
            "ma5": round(hist['MA5'].iloc[-1], 2),
            "ma20": round(hist['MA20'].iloc[-1], 2),
            "ma60": round(hist['MA60'].iloc[-1], 2),
        }
        return data, {"signal": macd_signal, "rsi": current_rsi, "bb": bb_status}, hist
    except Exception as e:
        st.error(f"獲取數據出錯: {e}")
        return None, None, None

# ====================== 主介面 ======================
symbol_input = st.text_input("輸入股票名稱或代碼", value="2513", placeholder="例如：台積電、2513、01347、0700.HK、快手...")

if st.button("開始分析", type="primary"):
    with st.spinner("正在獲取最新數據與生成報告..."):
        input_text = symbol_input.strip()
        symbol = stock_map.get(input_text, input_text.upper())

        data, macd_info, hist = get_stock_data(symbol)

        if not data:
            st.error("❌ 無法取得資料，請確認股票代碼是否正確。若為港股，請使用例如 0700.HK 或 01347.HK 格式。")
        else:
            # 左右佈局
            left_col, right_col = st.columns([1, 2])

            # 左手邊：資訊卡片
            with left_col:
                st.subheader(f"{data['name']}")
                st.caption(data['symbol'])

                st.markdown('<div class="info-card">', unsafe_allow_html=True)
                st.metric("目前股價", f"{data['price']} 元", f"{data['change_pct']}%")
                st.metric("異同移動平均線 (MACD) 訊號", macd_info['signal'])
                st.metric("相對強弱指數 (RSI-14)", f"{data['rsi']}")
                st.metric("布林帶位置", macd_info['bb'])
                st.metric("5日/20日/60日均線", f"{data['ma5']} / {data['ma20']} / {data['ma60']}")
                st.metric("更新時間", datetime.now().strftime("%H:%M:%S"))
                st.markdown('</div>', unsafe_allow_html=True)

            # 右手邊：技術圖表
            with right_col:
                # 創建子圖：價格走勢 + 成交量 + 相對強弱指數
                fig = make_subplots(
                    rows=3, cols=1,
                    shared_xaxes=True,
                    vertical_spacing=0.05,
                    row_heights=[0.5, 0.25, 0.25],
                    subplot_titles=("價格走勢 (K線、均線、布林帶)", "成交量", "相對強弱指數 (RSI)")
                )

                # K線
                fig.add_trace(go.Candlestick(
                    x=hist.index,
                    open=hist['Open'], high=hist['High'],
                    low=hist['Low'], close=hist['Close'],
                    name="K線"
                ), row=1, col=1)

                # 均線
                fig.add_trace(go.Scatter(x=hist.index, y=hist['MA5'], line=dict(color='orange', width=1), name="5日均線"), row=1, col=1)
                fig.add_trace(go.Scatter(x=hist.index, y=hist['MA20'], line=dict(color='cyan', width=1), name="20日均線"), row=1, col=1)
                fig.add_trace(go.Scatter(x=hist.index, y=hist['MA60'], line=dict(color='magenta', width=1), name="60日均線"), row=1, col=1)

                # 布林帶
                fig.add_trace(go.Scatter(x=hist.index, y=hist['BB_upper'], line=dict(color='gray', dash='dash'), name="布林上軌"), row=1, col=1)
                fig.add_trace(go.Scatter(x=hist.index, y=hist['BB_mid'], line=dict(color='gray', width=1), name="布林中軌"), row=1, col=1)
                fig.add_trace(go.Scatter(x=hist.index, y=hist['BB_lower'], line=dict(color='gray', dash='dash'), name="布林下軌"), row=1, col=1)

                # 成交量柱狀圖
                colors = ['red' if hist['Close'].iloc[i] < hist['Open'].iloc[i] else 'green' for i in range(len(hist))]
                fig.add_trace(go.Bar(x=hist.index, y=hist['Volume'], marker_color=colors, name="成交量"), row=2, col=1)

                # 相對強弱指數
                fig.add_trace(go.Scatter(x=hist.index, y=hist['RSI'], line=dict(color='purple', width=1), name="相對強弱指數"), row=3, col=1)
                # 超買超賣線
                fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1, annotation_text="超買")
                fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1, annotation_text="超賣")

                fig.update_layout(
                    title=f"{data['name']} ({data['symbol']}) 技術分析圖",
                    height=800,
                    template="plotly_dark",
                    paper_bgcolor="#0a0e17",
                    plot_bgcolor="#0a0e17",
                    xaxis_rangeslider_visible=False
                )

                st.plotly_chart(fig, use_container_width=True)

                # ========== 修改后的提示词（增加总结要求） ==========
                prompt = f"""
請用優雅專業的繁體中文撰寫分析報告：

股票：{data['name']} ({data['symbol']})
目前股價：{data['price']} 元
漲跌幅：{data['change_pct']}%
異同移動平均線 (MACD) 訊號：{macd_info['signal']}
相對強弱指數 (RSI-14)：{data['rsi']}（30以下超賣，70以上超買）
布林帶：{macd_info['bb']}
移動平均線：5日均線={data['ma5']}，20日均線={data['ma20']}，60日均線={data['ma60']}

請依序回答：
1. 目前趨勢判斷（結合均線排列、布林帶位置）
2. 技術面觀察（特別說明異同移動平均線、相對強弱指數的意義）
3. 操作建議（短期與長期）
4. 主要風險提醒
5. 綜合評分（滿分10分）與投資信心指數

**最後，請用一段話總結近期趨勢，並明確說明是否適合長期持有（必須包含理由）。**
"""

                with st.spinner("MiniMax 正在生成專業報告..."):
                    response = llm.invoke([HumanMessage(content=prompt)])
                    report = response.content

                    st.markdown("### 📝 專業分析報告")
                    st.markdown(f'<div class="report-box">{report}</div>', unsafe_allow_html=True)

# 側邊欄
with st.sidebar:
    st.write("### 使用說明")
    st.write("✅ 技術指標包含：K線、5/20/60日均線、布林帶、成交量、相對強弱指數 (RSI)、異同移動平均線 (MACD)")
    st.write("✅ 支援股票：台股、港股（含智譜2513、華虹01347）、A股、美股")
    st.write("💡 可直接輸入股票代碼，如 **2513**、**01347**、**688008**")
    st.caption(f"最後更新：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
