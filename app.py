import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 设置页面配置
st.set_page_config(page_title="枪械创伤患者住院时长预测系统", layout="centered")

# 加载模型和特征列表
@st.cache_resource
def load_assets():
    model = joblib.load('lgbm_model.pkl')
    features = joblib.load('top_20_features.pkl')
    # 获取模型训练时的完整特征顺序
    full_features = model.feature_name_
    return model, features, full_features

model, features, full_features = load_assets()

# 界面标题
st.title("🏥 枪械创伤患者住院时长预测系统")
st.markdown("""
本系统基于LightGBM模型，通过输入的20个临床指标预测患者是否为长住院。
短住院:住院天数<19天
长住院:住院天数≥19天
""")

# 定义 20 个可见特征的详细描述、范围和默认值 (按指定顺序)
feature_info = {
    'ISS': {'label': 'ISS (损伤严重程度评分)', 'min': 16, 'max': 75, 'default': 21, 'help': '损伤严重程度评分'},
    'GCS': {'label': 'GCS (格拉斯哥昏迷评分)', 'min': 3, 'max': 15, 'default': 15, 'help': '格拉斯哥昏迷评分'},
    '年龄': {'label': '年龄', 'min': 16, 'max': 120, 'default': 28, 'help': '患者年龄'},
    'BMI': {'label': 'BMI(体重指数)', 'min': 10.0, 'max': 60.0, 'default': 26.0, 'help': '体重指数'},
    '腹部创伤': {'label': '腹部创伤 (0:无, 1:有)', 'min': 0, 'max': 1, 'default': 0, 'help': '是否有腹部损伤'},
    '脉搏': {'label': '脉搏 (次/分)', 'min': 30, 'max': 200, 'default': 96, 'help': '入院脉搏'},
    '收缩压': {'label': '收缩压 (mmHg)', 'min': 40, 'max': 220, 'default': 122, 'help': '入院收缩压'},
    '头颈部创伤': {'label': '头颈部创伤 (0:无, 1:有)', 'min': 0, 'max': 1, 'default': 0, 'help': '是否有头颈部损伤'},
    'EMS响应时间': {'label': 'EMS响应时间 (分)', 'min': 0, 'max': 1500, 'default': 8, 'help': '急救响应时间'},
    '血氧饱和度': {'label': '血氧饱和度 (%)', 'min': 0, 'max': 100, 'default': 98, 'help': '入院血氧饱和度'},
    '体表创伤': {'label': '体表创伤 (0:无, 1:有)', 'min': 0, 'max': 1, 'default': 1, 'help': '是否有体表损伤'},
    '体温': {'label': '体温 (°C)', 'min': 20.0, 'max': 45.0, 'default': 37.0, 'help': '入院体温'},
    'EMS现场时间': {'label': 'EMS现场时间 (分)', 'min': 0, 'max': 1000, 'default': 10, 'help': '急救现场处理时间'},
    '合并症': {'label': '合并症 (0:无, 1:有)', 'min': 0, 'max': 1, 'default': 0, 'help': '是否有合并症'},
    '氧气补充': {'label': '氧气补充 (0:无, 1:有)', 'min': 0, 'max': 1, 'default': 0, 'help': '是否补充氧气'},
    'EMS运转时间': {'label': 'EMS运转时间 (分)', 'min': 0, 'max': 1500, 'default': 20, 'help': '急救转运时间'},
    '创伤意图': {'label': '创伤意图 (1-4)', 'min': 1, 'max': 4, 'default': 3, 'help': '创伤发生意图'},
    '呼吸频率': {'label': '呼吸频率 (次/分)', 'min': 0, 'max': 100, 'default': 20, 'help': '入院呼吸频率'},
    '胸部创伤': {'label': '胸部创伤 (0:无, 1:有)', 'min': 0, 'max': 1, 'default': 0, 'help': '是否有胸部损伤'},
    '医院床位': {'label': '医院床位 (1-4)', 'min': 1, 'max': 4, 'default': 4, 'help': '医院床位规模'},
}

# 9 个不可见特征的默认值
hidden_defaults = {
    '性别': 1,  # 男
    '创伤类型': 1, # 钝性伤
    '院前心脏骤停': 0, # 无
    '呼吸支持': 0, # 无
    '面部创伤': 0, # 无
    '四肢创伤': 0, # 无
    '医院教学状态': 1, # 教学
    '医院类型': 1, # 公立
    '医院级别': 1, # 一级
}

# 统一特征排序顺序 (按指定顺序)
sorted_features = [
    'ISS', 'GCS', '年龄', 'BMI', '腹部创伤', '脉搏', '收缩压', '头颈部创伤',
    'EMS响应时间', '血氧饱和度', '体表创伤', '体温', 'EMS现场时间', '合并症',
    '氧气补充', 'EMS运转时间', '创伤意图', '呼吸频率', '胸部创伤', '医院床位'
]

# 在主界面创建输入框
st.header("📋 请填写患者临床指标")
cols = st.columns(2)
input_data = {}

for i, feat in enumerate(sorted_features):
    info = feature_info[feat]
    with cols[i % 2]:
        if isinstance(info['default'], int):
            val = st.number_input(info['label'], min_value=int(info['min']), max_value=int(info['max']), value=int(info['default']), help=info['help'], key=feat)
        else:
            val = st.number_input(info['label'], min_value=float(info['min']), max_value=float(info['max']), value=float(info['default']), format="%.1f", help=info['help'], key=feat)
        input_data[feat] = val

# 居中显示预测按钮
st.markdown("<br>", unsafe_allow_html=True)
if st.button("🚀 开始预测", use_container_width=True, type="primary"):
    # 合并可见特征和隐藏特征
    all_input_data = {**input_data, **hidden_defaults}
    
    mapping = {
        'EMS运转时间': 'EMS转运时间',
    }
    
    model_input = {}
    for k, v in all_input_data.items():
        model_input[mapping.get(k, k)] = v
    
    input_df = pd.DataFrame([model_input])[full_features]
    
    # 获取概率和分类
    prob = model.predict_proba(input_df)[0][1]
    prediction = "长住院 (Long Stay)" if prob >= 0.5 else "短住院 (Short Stay)"
    
    # 显示结果
    st.divider()
    st.subheader("预测结果")
    
    if prob >= 0.5:
        st.error(f"该患者预测结果为: **{prediction}**")
    else:
        st.success(f"该患者预测结果为: **{prediction}**")
        
    st.write(f"长住院的预测概率为: **{prob:.2%}**")
    st.progress(float(prob))

st.divider()
st.info("注：本系统仅供学术研究参考，不作为临床诊断的唯一依据。")
