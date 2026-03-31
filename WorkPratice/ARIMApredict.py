import pandas as pd
import numpy as np
import Tool
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# Load the Excel file
file_path_refusals = "Data\\refusals_20240901_20240930.csv"
file_path_books="Data\\bookings_20240901_20240930.csv"
# 读取时间序列数据 (假设已经按时段进行了分割)
# 日期为索引，客人数量为值
data_refusal = pd.read_csv(file_path_refusals, usecols=["LocationId", "Count"], encoding="utf-8")
# Display the data
data_bookings = pd.read_csv(file_path_books, usecols=["bookings.idShop", "theDate", "bookingCourse.theTimeFrom", "bookingCourse.theTimeTo",
"bookingCourse.countAs", "bookingCourse.idStaff", "bookingCourse.sales", "bookingCourse.salesOption", "bookingCourse.isDesignation"], encoding="utf-8")
data_bookings_idShop = data_bookings["bookings.idShop"]
theDate = data_bookings["theDate"]

grouped_data = {theDate: group for theDate, group in data_bookings.groupby('theDate')}
time_interval = 30
def show_allshops_prediction(grouped_data):
    test = list()
    for theDate, item in grouped_data.items():
            data_item = Tool.count_number(item, time_interval)
            test.append(data_item['Customer_Count'].tolist())
    np_array = np.array(test) 
    return np_array

  
def show_sum_all_shops_prediction():
    # 假设数据是按时间顺序排列的，且每个时刻的数据是每日从8点到10点的小时数据
    # 数据格式： timestamp (时间), customer_count (每小时来店的客人数量)
    test = show_allshops_prediction(grouped_data)
    timestring = Tool.range_to_time(np.arange(len(test[0])), time_interval)
    # data = pd.DataFrame(columns=['Customer_Count','8'])
    data = pd.DataFrame(columns=timestring)
    # data['Customer_Count'] = test
    data = pd.concat([data, pd.DataFrame(test, columns=timestring)], ignore_index=True)
        # 将所有列的数据转换为数字型，非数字会变成 NaN
    data = data.apply(pd.to_numeric, errors='coerce')
    data.index = pd.date_range(start="2024-09-01", periods=len(data), freq='D') 
    last_row = data.iloc[-1]
    data = data.drop(data.index[-1])
    # 绘制原始时间序列数据
    timeClock = '14:00'
    data[timeClock].plot(title="Customer Count Over Time")
    plt.show()

    # 计算一阶差分
    data_diff = data[timeClock].diff().dropna()

    # # 绘制差分后的数据
    data_diff.plot(title="Differenced Data")
    plt.show()

    # # 计算2阶差.
    # data_2diff = data_diff.diff().dropna()
    # # # 绘制差分后的数据
    # data_2diff.plot(title="2 Differenced Data")
    # plt.show()
    # # 绘制 PACF 和 ACF 图来选择 ARIMA 参数
    plot_pacf(data_diff)
    plt.show()
    plot_acf(data_diff)
    plt.show()
    forecast_list = list()

    for column in data.columns:
            # 假设我们选择 p=1, d=1, q=1
        model = ARIMA(data[column], order=(6, 1, 7))
        model_fit = model.fit()

        # 输出模型的摘要
        # print(model_fit.summary())

        # 预测未来的 steps 个小时（即steps天的）
        forecast = model_fit.forecast(steps=1)
        forecast_list.append(forecast)
    # 打印预测结果
    # print(forecast)
    # 可视化预测结果
    # plt.plot(np.arange(len(data['14'])), data['14'], label='Historical Data')
    # plt.plot(np.arange(len(data['14']), len(data['14']) + 1), forecast, label='Forecasted Data', color='red')

    # for index, row in data.iterrows():
    #     plt.plot(timestring, row, label='real data (All Days)', color='blue')

    plt.plot(timestring, last_row, label='real 30th Data', color='black')
    plt.plot(timestring, forecast_list, label='Forecasted Data', color='red')
    plt.legend()
    plt.show()
# show_sum_all_shops_prediction()


def show_single_shop_predicetion():
    # for special shop prediction  2756, 3209
    idshop = 4
    if idshop in data_bookings["bookings.idShop"].values:
        idshop_bookings = data_bookings[data_bookings["bookings.idShop"] == idshop]
        idshop_Date_bookings = idshop_bookings.groupby('theDate')
        flag = list()
        time_interval = 30
        # theDate cannot be delete
        for theDate, item in idshop_Date_bookings:
                data_item = Tool.count_number(item, time_interval)
                flag.append(data_item['Customer_Count'].tolist())
        np_array = np.array(flag) 
        
        # 假设数据是按时间顺序排列的，且每个时刻的数据是每日从8点到10点的小时数据
        # 数据格式： timestamp (时间), customer_count (每小时来店的客人数量)
        timestring = Tool.range_to_time(np.arange(len(np_array[0])), time_interval)
        # data = pd.DataFrame(columns=['Customer_Count','8'])
        data = pd.DataFrame(columns=timestring)
        # data['Customer_Count'] = test
        data = pd.concat([data, pd.DataFrame(np_array, columns=timestring)], ignore_index=True)
            # 将所有列的数据转换为数字型，非数字会变成 NaN
        data = data.apply(pd.to_numeric, errors='coerce')
        data.index = pd.date_range(start="2024-09-01", periods=len(data), freq='D') 
        last_row = data.iloc[-1]
        data = data.drop(data.index[-1])
        # 绘制原始时间序列数据
        # timeClock = '13:00'
        # data[timeClock].plot(title="Customer Count Over Time")
        # plt.show()
        # # 计算一阶差分
        # data_diff = data[timeClock].diff().dropna()
        # # # 绘制差分后的数据
        # data_diff.plot(title="Differenced Data")
        # plt.show()
        # # # 计算2阶差.
        # # data_2diff = data_diff.diff().dropna()
        # # # # 绘制差分后的数据
        # # data_2diff.plot(title="2 Differenced Data")
        # # plt.show()
        # # # 绘制 ACF 和 ACF 图来选择 ARIMA 参数
        # plot_pacf(data_diff)
        # plt.show()
        # plot_acf(data_diff)
        # plt.show()
        forecast_list = list()
        for column in data.columns:
                # 假设我们选择 p=1, d=1, q=1
            model = ARIMA(data[column], order=(6, 1, 1))
            model_fit = model.fit()

            # 输出模型的摘要
            # print(model_fit.summary())

            # 预测未来的 steps 个小时（即steps天的）
            forecast = model_fit.forecast(steps=1)
            forecast_list.append(forecast)
        # 打印预测结果
        # print(forecast)

        # 可视化预测结果
        # plt.plot(np.arange(len(data['14'])), data['14'], label='Historical Data')
        # plt.plot(np.arange(len(data['14']), len(data['14']) + 1), forecast, label='Forecasted Data', color='red')
        # i = 1
        # for index, row in data.iterrows():
        #     if i == 7:
        #          break
        #     plt.plot(timestring, row, label='real data (All Days)', color='black')
        #     i += 1
        array1 = np.array(forecast_list)
        array2 = np.array(last_row)

        # 计算对应索引元素的方差
        variances = np.var([array1.flatten(), array2], axis=0)
        average_variances = sum(variances) / len(variances)
        print("对应索引的方差：", variances)
        print("对应索引的平均方差：", average_variances)

        plt.plot(timestring, last_row, label='real 30th Data', color='blue')
        plt.plot(timestring, forecast_list, label='Forecasted Data', color='red')
        plt.legend()
        plt.show()
    else:
        print('no idshop')

show_single_shop_predicetion()

# 56  0.1306316475918548   4  0.09348315007849907   7   0.13575326986921102   2840   0.1975912937518845  3196  0.3646369668537347
# 1453   0.369748014016805  307   0.28404668502002  2633   0.07919099111010866   420   0.17266293561533683  1527  0.0674192016075258
# 76  0.2180389203884237    87   0.11202559060559157    224    0.17075371576530307   355  0.1798358053874581  403   0.17180283920845985
# 2528  0.23724084255470637  2649  0.16547521520302416  2748  0.08489725207525611  2821  0.10476579858060266  2823  0.03342450486556509


# 56   0.13679481205317479  4  0.19386558637232962  7  0.1913979666604593  2840  0.29282772824262876 3196  0.29019225283313477
# 1453  0.47789187635032226  307  0.4834109616513496  2633  0.05858210924413855  420  0.2763477380551478  1527  0.08984477430989873
# 76  0.20777633954736624   87   0.17930034509732018   224  0.2489443776878262   355  0.16003629213502152   403  0.27290507733282926
# 2528  0.40796379358959317  2649  0.1628146760515301  2748  0.19903792175533258   2821  0.10252719637962569  2823  0.053999421315579006


idlist = [56, 4, 7, 2840, 3196, 1453, 307, 2633, 420, 1527, 76, 87, 224, 355, 403, 2528, 2649, 2748, 2821, 2823]
# idlist = ''.join(map(str, idlist))
idlist = list(map(str, idlist))
LTSM_MSE_LIST = [0.1306316475918548, 0.09348315007849907, 0.13575326986921102, 0.1975912937518845, 0.3646369668537347, 
0.369748014016805, 0.28404668502002, 0.07919099111010866, 0.17266293561533683, 0.0674192016075258, 0.2180389203884237, 
0.11202559060559157, 0.17075371576530307, 0.1798358053874581, 0.17180283920845985, 0.23724084255470637, 0.16547521520302416, 
0.08489725207525611, 0.10476579858060266, 0.03342450486556509]
ARIMA_MSE_LIST = [0.13679481205317479, 0.19386558637232962, 0.1913979666604593, 0.29282772824262876, 0.29019225283313477,
0.47789187635032226, 0.4834109616513496, 0.05858210924413855, 0.2763477380551478, 0.08984477430989873, 0.20777633954736624, 
0.17930034509732018, 0.2489443776878262, 0.16003629213502152, 0.27290507733282926, 0.40796379358959317, 0.1628146760515301,
0.19903792175533258, 0.10252719637962569, 0.053999421315579006]
plt.plot(idlist, LTSM_MSE_LIST, label='LTSM_MSE_LIST', color='blue')
plt.plot(idlist, ARIMA_MSE_LIST, label='ARIMA_MSE_LIST', color='red')
plt.title("LTSM VS ARIMA")
plt.xlabel("shopid")
plt.ylabel("30th predict mse")
plt.legend()
plt.show()