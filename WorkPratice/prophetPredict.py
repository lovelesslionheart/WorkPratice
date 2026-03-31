import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt
import numpy as np
import Tool

# 1. 准备数据
# 创建一个示例时间序列数据集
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
    # data.index = pd.date_range(start="2024-09-01", periods=len(data), freq='D') 
    last_row = data.iloc[-1]
    data = data.drop(data.index[-1])
# make prophet_data
    prophet_data = pd.DataFrame(columns=['ds', 'y'])
    prophet_data['ds'] = pd.date_range(start="2024-09-01", periods=len(data), freq='D') 
    prophet_data['y'] = data['12:00']
    

    # 2. 初始化 Prophet 模型
    holidays = pd.DataFrame({
            'holiday': ['敬老节', '秋分日'],
            'ds': pd.to_datetime(['2024-09-16', '2024-09-22']),
            'lower_window': 0,  # 假期当天
            'upper_window': 1   # 假期延续一天
        })
    # model = Prophet()
    model = Prophet(holidays=holidays)
    # 3. 拟合模型
    model.fit(prophet_data)
    # 4. 创建未来时间数据
    future = model.make_future_dataframe(periods=7)  # 预测未来periods天
    print(future.tail())  # 查看未来时间点的数据

    # 5. 进行预测
    forecast = model.predict(future)
    # # 6. 查看预测结果
    print(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail())  # 预测值及置信区间
    print(last_row['12:00'])
    # 7. 绘制预测结果
    model.plot(forecast)
    plt.title("Prophet Time Series Forecast")
    plt.xlabel("Date")
    plt.ylabel("y")
    plt.show()
    # 8. 查看预测成分（趋势和季节性）
    model.plot_components(forecast)
    plt.show() 


    # future_forecast = forecast[forecast['ds'] > prophet_data['ds'].max()]  # data['ds'].max() 是最后的历史时间点

    # # 提取时间和预测值
    # ds = future_forecast['ds']
    # yhat = future_forecast['yhat']
    # yhat_lower, yhat_upper = future_forecast['yhat_lower'], future_forecast['yhat_upper']
    # # 绘图
    # plt.plot(ds, yhat, marker='o', linestyle='-', label='Future Forecast', color='green')
    # plt.plot(ds, yhat_lower, marker='o', linestyle='-', label='Future Forecast', color='blue')
    # plt.plot(ds, yhat_upper, marker='o', linestyle='-', label='Future Forecast', color='blue')
    # plt.plot(ds, last_row['12:00'], marker='x', linestyle='-', label='real 30th', color='red')
    # plt.title("Future Forecast Values")
    # plt.xlabel("Date")
    # plt.ylabel("Prediction")
    # plt.legend()
    # plt.grid(True)
    # plt.show()
  
# show_sum_all_shops_prediction()


def show_single_shop_predicetion(id=403):
    # for special shop prediction  2756, 3209
    idshop = id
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
        # 数据格式： timestamp (时间), customer_count (每小时来店的客人数量)
        timestring = Tool.range_to_time(np.arange(len(np_array[0])), time_interval)
        # 假设数据是按时间顺序排列的，且每个时刻的数据是每日从8点到10点的小时数据
        # data = pd.DataFrame(columns=['Customer_Count','8'])
        data = pd.DataFrame(columns=timestring)
        # data['Customer_Count'] = test
        data = pd.concat([data, pd.DataFrame(np_array, columns=timestring)], ignore_index=True)
            # 将所有列的数据转换为数字型，非数字会变成 NaN
        data = data.apply(pd.to_numeric, errors='coerce')
        
        last_row = data.iloc[-1]
        data = data.drop(data.index[-1])
        
        forecast_list = list()
        forecast_upperBound = list()
        forecast_lowerBound = list()


        holidays = pd.DataFrame({
            'holiday': ['敬老节', '秋分日'],
            'ds': pd.to_datetime(['2024-09-16', '2024-09-22']),
            'lower_window': 0,  # 假期当天
            'upper_window': 1   # 假期延续一天
        })
        for column in data.columns:
            # make prophet_data
            prophet_data = pd.DataFrame(columns=['ds', 'y'])
            prophet_data['ds'] = pd.date_range(start="2024-09-01", periods=len(data), freq='D') 
            prophet_data['y'] = data[column]

            # 2. 初始化 Prophet 模型
            model = Prophet(holidays=holidays)
            # model = Prophet()
            # 3. 拟合模型
            model.fit(prophet_data)
            # 4. 创建未来时间数据
            future = model.make_future_dataframe(periods=1)  # 预测未来periods天
            # print(future.tail())  # 查看未来时间点的数据
            # 5. 进行预测
            forecast = model.predict(future)
            # # 6. 查看预测结果
            # print(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail())  # 预测值及置信区间
            # print(last_row['12:00'])
            
            future_forecast = forecast[forecast['ds'] > prophet_data['ds'].max()]  # data['ds'].max() 是最后的历史时间点
            forecast_list.append(future_forecast['yhat'])
            forecast_upperBound.append(future_forecast['yhat_upper'])
            forecast_lowerBound.append(future_forecast['yhat_lower'])
            model.plot(forecast)
            model.plot_components(forecast) 

        forecast_list = [float(series.iloc[-1]) for series in forecast_list]
        forecast_upperBound = [float(series.iloc[-1]) for series in forecast_upperBound]
        forecast_lowerBound = [float(series.iloc[-1]) for series in forecast_lowerBound]

        array1 = np.array(forecast_list)
        array2 = np.array(last_row)

        # 计算对应索引元素的方差
        variances = np.var([array1.flatten(), array2], axis=0)
        average_variances = sum(variances) / len(variances)
        error_list.append(average_variances)

        
        print("对应索引的方差：", variances)
        print("对应索引的平均方差：", average_variances)

        
        # 7. 绘制预测结果

        plt.plot(timestring, forecast_list, label='Prediction', color='blue')
        
        # 绘制置信区间为虚背景
        plt.fill_between(timestring, forecast_lowerBound, forecast_upperBound, color='blue', alpha=0.2, label='Confidence Interval')
        plt.plot(timestring, last_row, marker='x', linestyle='-', label='real 30th', color='red')
        plt.title("30th day Prophet Time Series Forecast")
        plt.xlabel("Time")
        plt.ylabel("Prediction")
        plt.legend()
        plt.grid(True)
        plt.show()    
    else:
        print('no idshop')

error_list = list()
# show_single_shop_predicetion(4)
idlist = [56, 4, 7, 2840, 3196, 1453, 307, 2633, 420, 1527, 76, 87, 224, 355, 403, 2528, 2649, 2748, 2821, 2823]

# for id in idlist:
#     show_single_shop_predicetion(id)
# print(error_list)

# LSTM
# 56  0.1306316475918548   4  0.09348315007849907   7   0.13575326986921102   2840   0.1975912937518845  3196  0.3646369668537347
# 1453   0.369748014016805  307   0.28404668502002  2633   0.07919099111010866   420   0.17266293561533683  1527  0.0674192016075258
# 76  0.2180389203884237    87   0.11202559060559157    224    0.17075371576530307   355  0.1798358053874581  403   0.17180283920845985
# 2528  0.23724084255470637  2649  0.16547521520302416  2748  0.08489725207525611  2821  0.10476579858060266  2823  0.03342450486556509

# ARIMA
# 56   0.13679481205317479  4  0.19386558637232962  7  0.1913979666604593  2840  0.29282772824262876 3196  0.29019225283313477
# 1453  0.47789187635032226  307  0.4834109616513496  2633  0.05858210924413855  420  0.2763477380551478  1527  0.08984477430989873
# 76  0.20777633954736624   87   0.17930034509732018   224  0.2489443776878262   355  0.16003629213502152   403  0.27290507733282926
# 2528  0.40796379358959317  2649  0.1628146760515301  2748  0.19903792175533258   2821  0.10252719637962569  2823  0.053999421315579006

# propeht with holiday
# 0.23544727842373053, 0.3019702385282952, 0.213623725926737, 0.21799163701140287, 0.29746756824734666, 
# 0.06740038246179358, 0.30881218803499305, 0.13171039795829295, 0.17069552781188244, 0.15584946065522853, 
# 0.36919071596811986, 0.2533952848049686, 0.28958510384776365, 0.12363166337984038, 0.05978190480302623, 
# 0.3266563712115503, 0.10209165995991862, 0.18535025131568875,  0.22733900749144093, 0.10346822759703588


# prophet without holiday
# 0.10828986039552123, 0.14916834260926143, 0.10246280808145367, 0.350919339045914, 0.38284079417668465, 
# 0.2164316482982798, 0.27542057991011615, 0.07437483852250773, 0.31464276215211984, 0.08980589098059731, 
# 0.21472556169846221, 0.18656175188287344, 0.18185291223605002, 0.16474506187105623, 0.15383972589768452,
# 0.27964521797116826, 0.1294344792565776, 0.19208267414064734, 0.1064625462203482, 0.04338304500225759


# 2748  0.18535025131568875  2821  0.22733900749144093  2823  0.10346822759703588

idlist = [56, 4, 7, 2840, 3196, 1453, 307, 2633, 420, 1527, 76, 87, 224, 355, 403, 2528, 2649, 2748, 2821, 2823]
# idlist = ''.join(map(str, idlist))
idlist = list(map(str, idlist))
LSTM_MSE_LIST = [0.1306316475918548, 0.09348315007849907, 0.13575326986921102, 0.1975912937518845, 0.3646369668537347, 
0.369748014016805, 0.28404668502002, 0.07919099111010866, 0.17266293561533683, 0.0674192016075258, 0.2180389203884237, 
0.11202559060559157, 0.17075371576530307, 0.1798358053874581, 0.17180283920845985, 0.23724084255470637, 0.16547521520302416, 
0.08489725207525611, 0.10476579858060266, 0.03342450486556509]
ARIMA_MSE_LIST = [0.13679481205317479, 0.19386558637232962, 0.1913979666604593, 0.29282772824262876, 0.29019225283313477,
0.47789187635032226, 0.4834109616513496, 0.05858210924413855, 0.2763477380551478, 0.08984477430989873, 0.20777633954736624, 
0.17930034509732018, 0.2489443776878262, 0.16003629213502152, 0.27290507733282926, 0.40796379358959317, 0.1628146760515301,
0.19903792175533258, 0.10252719637962569, 0.053999421315579006]
propeht_with_holiday = [0.23544727842373053, 0.3019702385282952, 0.213623725926737, 0.21799163701140287, 0.29746756824734666, 
0.06740038246179358, 0.30881218803499305, 0.13171039795829295, 0.17069552781188244, 0.15584946065522853, 
0.36919071596811986, 0.2533952848049686, 0.28958510384776365, 0.12363166337984038, 0.05978190480302623, 
0.3266563712115503, 0.10209165995991862, 0.18535025131568875,  0.22733900749144093, 0.10346822759703588]
prophet_without_holiday = [0.10828986039552123, 0.14916834260926143, 0.10246280808145367, 0.350919339045914, 0.38284079417668465, 
0.2164316482982798, 0.27542057991011615, 0.07437483852250773, 0.31464276215211984, 0.08980589098059731, 
0.21472556169846221, 0.18656175188287344, 0.18185291223605002, 0.16474506187105623, 0.15383972589768452,
0.27964521797116826, 0.1294344792565776, 0.19208267414064734, 0.1064625462203482, 0.04338304500225759]
categories = ['LSTM', 'Prophet', 'ARIMA']
x = np.arange(len(categories))  # 分类位置
width = 0.5
plt.bar(x[0], np.mean(LSTM_MSE_LIST), width, label='LSTM_MSE', color='blue')
plt.bar(x[1], np.mean(prophet_without_holiday), width, label='Prophet_MSE', color='green')
plt.bar(x[2], np.mean(ARIMA_MSE_LIST), width, label='ARIMA_MSE', color='red')
# plt.plot(idlist, propeht_with_holiday, label='propeht_with_holiday_MSE', color='green')
plt.xticks(x, categories)
plt.title("Average_MSE_compared")
plt.xlabel("Model")
plt.ylabel("Average_MSE")
plt.legend()
plt.show()



