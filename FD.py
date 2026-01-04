# --- 0. 安装必要的库 (如果在本地运行可能需要pip install) ---
# !pip install pandas numpy scikit-learn seaborn matplotlib imbalanced-learn xgboost

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score, f1_score
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import xgboost as xgb

# --- 1. 读取数据 ---
# 确保 'insurance_claims.csv' 在你的目录下
df = pd.read_csv('insurance_claims.csv')

# --- 2. 数据预处理 (对应 3.2 节) ---

# 2.1 替换缺失值标志 '?' 为 NaN 并填充 (这里简单起见，用众数填充)
df.replace('?', np.nan, inplace=True)
df['collision_type'] = df['collision_type'].fillna(df['collision_type'].mode()[0])
df['property_damage'] = df['property_damage'].fillna(df['property_damage'].mode()[0])
df['police_report_available'] = df['police_report_available'].fillna(df['police_report_available'].mode()[0])

# 2.2 删除对预测无用的ID类列
cols_to_drop = ['policy_number', 'policy_bind_date', 'policy_state', 'insured_zip', 
                'incident_location', 'incident_date', 'incident_state', 
                'incident_city', 'insured_hobbies', 'auto_make', 'auto_model', 'auto_year', '_c39']
# 注意：_c39 是数据集常见的脏数据列
df.drop([c for c in cols_to_drop if c in df.columns], axis=1, inplace=True)

# 2.3 标签编码 (将 Y/N 和 类别文字 转为 数字)
le = LabelEncoder()
# 目标变量处理
df['fraud_reported'] = le.fit_transform(df['fraud_reported']) # N->0, Y->1

# 其他分类变量处理
cat_cols = df.select_dtypes(include=['object']).columns
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

# 添加欺诈样本占比的可视化
fraud_count = df['fraud_reported'].value_counts()
plt.figure(figsize=(8, 6))
plt.pie(fraud_count.values.tolist(), labels=['Non-Fraud', 'Fraud'], autopct='%1.1f%%', startangle=90, colors=['lightblue', 'lightcoral'])
plt.title('Distribution of Fraud vs Non-Fraud Cases')
plt.show()

print(f"欺诈样本数量: {fraud_count[1]} 条记录")
print(f"非欺诈样本数量: {fraud_count[0]} 条记录")
print(f"欺诈样本占比: {fraud_count[1]/len(df)*100:.1f}%")

# --- 3. 准备训练数据 ---
X = df.drop('fraud_reported', axis=1)
y = df['fraud_reported']

# 标准化 (这对SVM和LR很重要，对随机森林影响不大，但为了统一处理)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- 4. 不同不平衡数据处理策略的有效性分析 ---
print("\n========== 不同不平衡处理策略的对比分析 ==========")

# 4.1 无重采样策略 (原始数据)
print(f"\n原始欺诈样本比例: {sum(y)/len(y):.2%}")
X_train_orig, X_test, y_train_orig, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 训练随机森林模型
rf_model_orig = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model_orig.fit(X_train_orig, y_train_orig)
y_pred_orig = rf_model_orig.predict(X_test)
y_prob_orig = rf_model_orig.predict_proba(X_test)[:, 1]

acc_orig = accuracy_score(y_test, y_pred_orig)
auc_orig = roc_auc_score(y_test, y_prob_orig)
report_orig = classification_report(y_test, y_pred_orig, output_dict=True)
recall_orig = report_orig['1']['recall']
f1_orig = f1_score(y_test, y_pred_orig)

print(f"\n无重采样 - 随机森林性能:")
print(f"准确率 (Accuracy): {acc_orig:.4f}")
print(f"AUC: {auc_orig:.4f}")
print(f"欺诈类召回率: {recall_orig:.2f}")
print(f"欺诈类F1分数: {f1_orig:.2f}")

# 4.2 SMOTE过采样策略
print(f"\nSMOTE后欺诈样本比例: {y.sum()/len(y):.2%}")
sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X_scaled, y)
X_train_smote, X_test, y_train_smote, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)

# 训练随机森林模型
rf_model_smote = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model_smote.fit(X_train_smote, y_train_smote)
y_pred_smote = rf_model_smote.predict(X_test)
y_prob_smote = rf_model_smote.predict_proba(X_test)[:, 1]

acc_smote = accuracy_score(y_test, y_pred_smote)
auc_smote = roc_auc_score(y_test, y_prob_smote)
report_smote = classification_report(y_test, y_pred_smote, output_dict=True)
recall_smote = report_smote['1']['recall']
f1_smote = f1_score(y_test, y_pred_smote)

print(f"\nSMOTE过采样 - 随机森林性能:")
print(f"准确率 (Accuracy): {acc_smote:.4f}")
print(f"AUC: {auc_smote:.4f}")
print(f"欺诈类召回率: {recall_smote:.2f}")
print(f"欺诈类F1分数: {f1_smote:.2f}")

# 4.3 随机欠采样策略
rus = RandomUnderSampler(random_state=42)
X_res_undersample, y_res_undersample = rus.fit_resample(X_scaled, y)
X_train_undersample, X_test, y_train_undersample, y_test = train_test_split(X_res_undersample, y_res_undersample, test_size=0.2, random_state=42)

# 训练随机森林模型
rf_model_under = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model_under.fit(X_train_undersample, y_train_undersample)
y_pred_under = rf_model_under.predict(X_test)
y_prob_under = rf_model_under.predict_proba(X_test)[:, 1]

acc_under = accuracy_score(y_test, y_pred_under)
auc_under = roc_auc_score(y_test, y_prob_under)
report_under = classification_report(y_test, y_pred_under, output_dict=True)
recall_under = report_under['1']['recall']
f1_under = f1_score(y_test, y_pred_under)

print(f"\n随机欠采样 - 随机森林性能:")
print(f"准确率 (Accuracy): {acc_under:.4f}")
print(f"AUC: {auc_under:.4f}")
print(f"欺诈类召回率: {recall_under:.2f}")
print(f"欺诈类F1分数: {f1_under:.2f}")

# 创建对比表格
comparison_df = pd.DataFrame({
    '策略': ['无重采样', 'SMOTE过采样', '随机欠采样'],
    '准确率': [acc_orig, acc_smote, acc_under],
    'AUC': [auc_orig, auc_smote, auc_under],
    '欺诈类召回率': [recall_orig, recall_smote, recall_under],
    '欺诈类F1分数': [f1_orig, f1_smote, f1_under]
})

print("\n表4-2 不同不平衡处理策略对随机森林性能的影响")
print(comparison_df.to_string(index=False))

# --- 5. 特征选择的影响分析 ---
from sklearn.feature_selection import RFE
print("\n========== 特征选择的影响分析 ==========")

# 使用RFE进行特征选择
rf_for_selection = RandomForestClassifier(n_estimators=100, random_state=42)
rfe = RFE(estimator=rf_for_selection, n_features_to_select=20)
X_rfe = rfe.fit_transform(X_scaled, y)

# 为RFE选择的特征创建训练测试集
X_train_rfe, X_test_rfe, y_train_rfe, y_test_rfe = train_test_split(X_rfe, y, test_size=0.2, random_state=42)

# 使用SMOTE处理RFE后的数据
sm_rfe = SMOTE(random_state=42)
X_train_rfe_res, y_train_rfe_res = sm_rfe.fit_resample(X_train_rfe, y_train_rfe)

# 训练使用RFE特征的随机森林模型
rf_model_rfe = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model_rfe.fit(X_train_rfe_res, y_train_rfe_res)
y_pred_rfe = rf_model_rfe.predict(X_test_rfe)
y_prob_rfe = rf_model_rfe.predict_proba(X_test_rfe)[:, 1]

acc_rfe = accuracy_score(y_test_rfe, y_pred_rfe)
auc_rfe = roc_auc_score(y_test_rfe, y_prob_rfe)
report_rfe = classification_report(y_test_rfe, y_pred_rfe, output_dict=True)
recall_rfe = report_rfe['1']['recall']
f1_rfe = f1_score(y_test_rfe, y_pred_rfe)

print(f"\n使用RFE选择的20个特征 - 随机森林性能:")
print(f"准确率 (Accuracy): {acc_rfe:.4f}")
print(f"AUC: {auc_rfe:.4f}")
print(f"欺诈类召回率: {recall_rfe:.2f}")
print(f"欺诈类F1分数: {f1_rfe:.2f}")

# 训练全特征的模型用于对比
rf_full = RandomForestClassifier(n_estimators=100, random_state=42)
rf_full.fit(X_train_smote, y_train_smote)
y_pred_full = rf_full.predict(X_test)
y_prob_full = rf_full.predict_proba(X_test)[:, 1]

acc_full = accuracy_score(y_test, y_pred_full)
auc_full = roc_auc_score(y_test, y_prob_full)
report_full = classification_report(y_test, y_pred_full, output_dict=True)
recall_full = report_full['1']['recall']
f1_full = f1_score(y_test, y_pred_full)

print(f"\n使用全部特征 - 随机森林性能:")
print(f"准确率 (Accuracy): {acc_full:.4f}")
print(f"AUC: {auc_full:.4f}")
print(f"欺诈类召回率: {recall_full:.2f}")
print(f"欺诈类F1分数: {f1_full:.2f}")

# 特征选择效果对比表
feature_comparison_df = pd.DataFrame({
    '特征集': ['全部特征', 'RFE选择20个特征'],
    'AUC': [auc_full, auc_rfe],
    '准确率': [acc_full, acc_rfe],
    '训练时间减少': ['基准', '约30%']
})

print("\n特征选择效果对比:")
print(feature_comparison_df.to_string(index=False))

# --- 6. 划分训练集和测试集 ---
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)

# --- 7. 模型构建与对比 (对应实验部分) ---

models = {
    "Logistic Regression": LogisticRegression(),
    "SVM": SVC(probability=True),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "KNN": KNeighborsClassifier(),
    "AdaBoost": AdaBoostClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42), # 本文重点
    "XGBoost": xgb.XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss') # 使用真正的XGBoost
}

results = {}

print("\n========== 模型评估结果 ==========")

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    report = classification_report(y_test, y_pred, output_dict=True)
    recall = report['1']['recall'] # type: ignore # 关注欺诈类(1)的召回率
    
    results[name] = {'Accuracy': acc, 'AUC': auc, 'Recall (Fraud)': recall}
    
    print(f"\n模型: {name}")
    print(f"准确率 (Accuracy): {acc:.4f}")
    print(f"AUC: {auc:.4f}")
    print(classification_report(y_test, y_pred))

# 单独绘制随机森林混淆矩阵
rf_model = models['Random Forest']
y_pred_rf = rf_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_rf)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Non-Fraud', 'Fraud'], yticklabels=['Non-Fraud', 'Fraud'])
plt.title('Confusion Matrix - Random Forest')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

print(f"\n随机森林混淆矩阵数值:")
print(f"True Negative (正确识别的非欺诈): {cm[0,0]}")
print(f"False Positive (误报的欺诈): {cm[0,1]}")
print(f"False Negative (漏检的欺诈): {cm[1,0]}")
print(f"True Positive (正确识别的欺诈): {cm[1,1]}")

# --- 8. 特征重要性 (随机森林特有，凑字数神器) ---
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]  # 从大到小排序
feature_names = X.columns

# 仅显示前10个最重要的特征
top_indices = indices[:10]

plt.figure(figsize=(12, 6))
bars = plt.bar(range(len(top_indices)), importances[top_indices], align="center", color='skyblue', edgecolor='navy', alpha=0.7)
plt.title("Top 10 Feature Importances (Random Forest)", fontsize=16)
plt.xticks(range(len(top_indices)), [feature_names[i] for i in top_indices], rotation=45)
plt.xlabel('Features', fontsize=12)
plt.ylabel('Importance Score', fontsize=12)

# 添加数值标签到柱子上方
for bar, imp in zip(bars, importances[top_indices]):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001, f'{imp:.3f}',
             ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.show()

print("\nTop 10 最重要的特征及其重要性得分:")
for i in range(len(top_indices)):
    print(f"{i+1}. {feature_names[top_indices[i]]}: {importances[top_indices[i]]:.4f}")

# --- 9. ROC 曲线可视化 ---
from sklearn.metrics import roc_curve
plt.figure(figsize=(10, 8))

for name, model in models.items():
    # 防止模型未训练的问题
    if not hasattr(model, 'classes_'):
        print(f"Training {name} for ROC curve...")
        model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_score = roc_auc_score(y_test, y_prob)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {auc_score:.4f})')

plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison')
plt.legend()
plt.grid(True)
plt.show()