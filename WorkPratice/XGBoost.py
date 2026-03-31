import pandas as pd
import numpy as np
import Tool
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier



# 1. 准备数据
# 创建一个示例时间序列数据集
# Load the Excel file
file_path_products = "ProductData\\products.csv"
file_path_process_history="ProductData\\process_history.csv"
# 读取时间序列数据 (假设已经按时段进行了分割)
# 日期为索引，客人数量为值
data_products = pd.read_csv(file_path_products, encoding="utf-8")
# ata_process_history = pd.read_csv(file_path_process_history, encoding="utf-8")
			
data_process_history = pd.read_csv(file_path_process_history, usecols=["productNo", "orderNo", "processCode", "processDetailCode"], encoding="utf-8")

unique_product_no_count = data_process_history['productNo'].nunique()	
print(unique_product_no_count)	
# data_process_history = data_process_history.drop(['inputDate', 'startDate', 'endDate'], axis=1)
data_process_history = data_process_history.drop_duplicates(subset=['orderNo', 'productNo'], keep='first')

data_process_history['process_combined'] = data_process_history['processCode'].astype(str) + "," + data_process_history['processDetailCode'].astype(str)
unique_product_no_count = data_process_history['process_combined'].nunique()	
print(unique_product_no_count)	
def map_strings_to_series(data):
    """
    将多个字符串变量中的唯一字符串映射为单个字符，并返回映射后的 Pandas Series。
    :param data: 包含多个字符串的列表或 Series。
    :return: 映射表和映射后的 Pandas Series。
    """
    # Step 1: 提取所有唯一字符串
    all_strings = pd.Series(data).explode().unique()  # 获取所有唯一字符串

    # Step 2: 生成映射表（使用 Unicode 字符）
    characters = (chr(i) for i in range(1, 0x110000) if not chr(i).isspace())  # 排除空白字符
    if len(all_strings) > 0x10FFFF:
        raise ValueError("唯一字符串数量超过 Unicode 范围。")
    mapping = {string: char for string, char in zip(all_strings, characters)}

    # Step 3: 映射数据并转换为 Pandas Series
    mapped_series = pd.Series(data).apply(
        lambda x: ''.join(mapping[item] for item in x) if isinstance(x, list) else mapping[x]
    )
    
    return mapping, mapped_series

mapping, mapped_series = map_strings_to_series(data_process_history['process_combined'])

print("映射表:")
print(mapping)

print("\n映射后的 Series:")
print(mapped_series)
data_process_history['process_combined'] = mapped_series

groupby_data = data_process_history.groupby('productNo').agg({
    'process_combined': lambda x: ', '.join(x),  # 合并为字符串
}).reset_index()


data = pd.merge(groupby_data, data_products, on='productNo', how='inner')

# data = data.fillna(0)
encoder = LabelEncoder()

# data['productNo'] = encoder.fit_transform(data['productNo'].astype(str))
data['spec1'] = encoder.fit_transform(data['spec1'].astype(str))
data['spec2'] = encoder.fit_transform(data['spec2'].astype(str))
data['spec3'] = encoder.fit_transform(data['spec3'].astype(str))
data['spec4'] = encoder.fit_transform(data['spec4'].astype(str))
data['spec5'] = encoder.fit_transform(data['spec5'].astype(str))
data['newOrRepair'] = encoder.fit_transform(data['newOrRepair'].astype(str))
# data['process_combined'] = encoder.fit_transform(data['process_combined'].astype(str))


data = data.drop(['productNo'], axis=1)
data = data.iloc[: 5000]
# data = data.sample(n=50000, random_state=42)


# # 获取唯一值并创建映射表
# unique_values = data['process_combined'].unique()
# value_to_int = {val: idx + 1 for idx, val in enumerate(unique_values)}

# # 将字符串列映射为整数
# data['process_combined_mapped'] = data['process_combined'].map(value_to_int)

# # 显示结果
# print("映射表：")
# print(value_to_int)
# print("\n映射后的数据：")
# print(data)


y_combined = data['process_combined']
# y_combined = pd.Series(y_combined)  # 如果 y 是 numpy 数组，先转为 Series


X = data.drop('process_combined', axis=1)
X = X.astype('int32', errors='ignore')

X_train, X_test, y_train, y_test = train_test_split(X, y_combined, test_size=0.2, random_state=42)

# 3. 定义模型
model = XGBClassifier(
    n_estimators=50,  # 树的数量
    learning_rate=0.1,  # 学习率
    max_depth=3,  # 树的深度
    random_state=42
)



# 创建 LabelEncoder 实例
label_encoder = LabelEncoder()

# 将 y_train 转换为从 0 开始的连续整数
y_train_encoded = label_encoder.fit_transform(y_train)

# 训练模型
model.fit(X_train, y_train_encoded)


# # 4. 训练模型
# model.fit(X_train, y_train)

# 5. 预测
y_pred = model.predict(X_test)

# 将预测结果还原为原始标签
y_pred_original = label_encoder.inverse_transform(y_pred)

# 5. 评估模型
print("分类报告：")
# print(classification_report(y_test, y_pred))
# print(f"准确率: {accuracy_score(y_test, y_pred):.2f}")
y_test = y_test.to_numpy()

def edit_distance(s1, s2):
    """计算两个字符串的编辑距离"""
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1]) + 1
                
    return dp[m][n]

def edit_normal_distance(s1, s2):
    """计算两个字符串的编辑距离"""
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1]) + 1
                
    return dp[m][n]/max(m, n)
    # /max(m, n)

def calculate_average_edit_distance(arr1, arr2):
    """计算两个numpy.ndarray中相同索引字符串的编辑距离平均值"""
    if len(arr1) != len(arr2):
        raise ValueError("两个数组长度不一致")
    edit_distances = [
        edit_distance(str(arr1[i]).replace(',', '').replace(' ', ''), str(arr2[i]).replace(',', '').replace(' ', ''))
        for i in range(len(arr1))
    ]
    edit_normal_distances = [
        edit_normal_distance(str(arr1[i]).replace(',', '').replace(' ', ''), str(arr2[i]).replace(',', '').replace(' ', ''))
        for i in range(len(arr1))
    ]
    print(edit_distances)
    return edit_distances, edit_normal_distances


average_distance, average_normal_distance = calculate_average_edit_distance(y_test, y_pred_original)
print(f"平均编辑距离: {average_distance}")
print(f"平均归一化编辑距离: {average_normal_distance}")


inverse_mapping = {v: k for k, v in mapping.items()}
# 定义还原函数
def restore_series(mapped_series):
    """
    根据逆映射表将映射后的 Series 还原为原始字符串。
    :param mapped_series: 映射后的 Pandas Series。
    :return: 还原后的 Pandas Series。
    """
    return mapped_series.apply(
        lambda x: [inverse_mapping[char] for char in x] if isinstance(x, str) else x
    )

# 使用逆映射表还原数据
y_test_reversed = restore_series(pd.Series(y_test[0].replace(',', '').replace(' ', '')))
# data_process_history['process_combined'] = restore_series(data_process_history['process_combined'])
y_pred_reversed = restore_series(pd.Series(y_pred_original[0].replace(',', '').replace(' ', '')))
print("\n还原后的 Series:")
print(y_test_reversed)

max_length = max(len(y_test_reversed[0]), len(y_pred_reversed[0]))
y_test_show = np.pad(y_test_reversed[0], (0, max_length - len(y_test_reversed[0])), constant_values=np.nan)
y_pred_show = np.pad(y_pred_reversed[0], (0, max_length - len(y_pred_reversed[0])), constant_values=np.nan)

# print("填充后的 x:", x_padded)
# print("填充后的 y:", y_padded)
plt.plot(range(1, len(y_test_show) + 1), y_test_show, marker='o', linestyle='-', label='test', color='green')
plt.plot(range(1, len(y_test_show) + 1), y_pred_show, marker='o', linestyle='-', label='Forecast', color='blue')
plt.xticks(range(1, len(y_test_show) + 1))
plt.title(f"edit_distance: {average_distance[0]}")
plt.xlabel("order")
plt.ylabel("'processCode_processDetailCode'")
plt.legend()
plt.grid(True)
plt.show()


# # 构造反向映射表
# reverse_mapping = {v: k for k, v in mapping.items()}

# # 将映射后的 Series 还原为原始字符串 Series
# restored_series = pd.Series(y_pred).apply(
#     lambda x: [reverse_mapping[char] for char in x]  # 将每个字符映射回原字符串
# )

# print("还原后的 Series:")
# print(restored_series)


# # 绘图
# y_test_show = y_test[: 30]
# y_test_show_index_strings_ = [str(num) for num in y_test_show.index.tolist()]
# plt.plot(y_test_show_index_strings_, y_test_show, marker='o', linestyle='-', label='test', color='green')
# plt.plot(y_test_show_index_strings_, y_pred[: 30], marker='o', linestyle='-', label='Forecast', color='blue')
# plt.title(f"accuracy: {accuracy_score(y_test, y_pred):.2f}")
# plt.xlabel("index")
# plt.ylabel("'processCode_processDetailCode'")
# plt.legend()
# plt.grid(True)
# plt.show()
