import pandas as pd
import Tool
import numpy as np
import asyncio

from statsmodels.tsa.ar_model import AutoReg
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error as mse
from sklearn.model_selection import train_test_split

# Load the Excel file
file_path_refusals = "Data\\refusals_20240901_20240930.csv"
file_path_books="Data\\bookings_20240901_20240930.csv"


# load_data
data_refusal = pd.read_csv(file_path_refusals, usecols=["LocationId", "Count"], encoding="utf-8")
# Display the data
data_bookings = pd.read_csv(file_path_books, usecols=["bookings.idShop", "theDate", "bookingCourse.theTimeFrom", "bookingCourse.theTimeTo",
"bookingCourse.countAs", "bookingCourse.idStaff", "bookingCourse.sales", "bookingCourse.salesOption", "bookingCourse.isDesignation"], encoding="utf-8")
data_bookings_idShop = data_bookings["bookings.idShop"]
theDate = data_bookings["theDate"]
# data_bookingCountAndSales = pd.DataFrame(list(data_bookings.items()), columns=['bookingCourse.countAs', 'Customer_Count']) 
# index =data_bookings["bookingCourse.countAs"][data_bookings["bookingCourse.countAs"] != 1].index
# index =data_bookings["bookingCourse.theTimeFrom"][data_bookings["bookingCourse.theTimeFrom"] == 80000 ].index
# print(index)



# plt.figure(figsize=(10, 6))  # 设置图形的尺寸
# divide to group by date
# grouped_data = {theDate: group for theDate, group in data_bookings.groupby('theDate')}

  
# for 30days data
# Tool.every_date_compare(grouped_data)

# time_interval = 60
# For all shops

# All_shops_bookings = Tool.count_number(data_bookings, time_interval)
# Tool.plot_data(All_shops_bookings)


# For a shop
# idshop = 4
# if idshop in data_bookings["bookings.idShop"].values:
#     idshop_bookings = data_bookings[data_bookings["bookings.idShop"] == idshop]
#     idshop_data = Tool.count_number(idshop_bookings, time_interval)
#     Tool.plot_data(idshop_data)
# else:
#     print('no idshop')

def salesoption_and_number():
    result = data_bookings.groupby("bookings.idShop")["bookingCourse.salesOption"].sum()  # 按 shopid 分组并求和 salesOption
    shop_ids_with_more_salesoption = result[(result < 300000) & (result >= 200000)].index.tolist()
    filtered_data = data_bookings[data_bookings["bookings.idShop"].isin(shop_ids_with_more_salesoption)]
    grouped_data = {theDate: group for theDate, group in filtered_data.groupby('theDate')}
    # & (result <= 200000)
    shop_ids_with_less_salesoption = result[(result < 200000) ].index.tolist()
    filtered_data2 = data_bookings[data_bookings["bookings.idShop"].isin(shop_ids_with_less_salesoption)]
    grouped_data2 = {theDate: group for theDate, group in filtered_data2.groupby('theDate')}
    # 3. 打印结果
    print("SalesOption more 的 shopid:", shop_ids_with_more_salesoption)
    print('len', len(shop_ids_with_more_salesoption))
    len1 = len(shop_ids_with_more_salesoption)
    len2 = len(shop_ids_with_less_salesoption)

    time_interval = 60
    time_date_dataswith_moreSaleOption = Tool.getTime_date_data(grouped_data, time_interval)
    time_date_dataswith_lessSaleOption= Tool.getTime_date_data(grouped_data2, time_interval)
# Tool.plot_allshops_prediction_data(time_date_dataswith_moreSaleOption, time_date_dataswith_lessSaleOption, time_interval, len1, len2)


def show_allshops_prediction(grouped_data):
    time_interval = 60
    time_date_datas = Tool.getTime_date_data(grouped_data, time_interval)
    train_datas, fiveDays_predictions, y_true, history = Tool.LSTM_algorithm(time_date_datas)
    # plot loss
    Tool.plot_valLoss_and_trainLoss(history)
    # plot prediction
    Tool.plot_prediction_data(train_datas, y_true, fiveDays_predictions, time_interval)

# plot 30dates datas
# Tool.plot_all_datas(train_datas, data)

# plot last 5days datas
# s=5
# Tool.plot_last_s_days_datas(train_datas, data, s)

# 56  0.1306316475918548   4  0.09348315007849907   7   0.13575326986921102   2840   0.1975912937518845  3196  0.3646369668537347
# 1453   0.369748014016805  307   0.28404668502002  2633   0.07919099111010866   420   0.17266293561533683  1527  0.0674192016075258
# 76  0.2180389203884237    87   0.11202559060559157    224    0.17075371576530307   355  0.1798358053874581  403   0.17180283920845985
# 2528  0.23724084255470637  2649  0.16547521520302416  2748  0.08489725207525611  2821  0.10476579858060266  2823  0.03342450486556509

def show_single_shop_predicetion():
    # for special shop prediction  2756, 3209
    idshop = 4
    if idshop in data_bookings["bookings.idShop"].values:
        idshop_bookings = data_bookings[data_bookings["bookings.idShop"] == idshop]
        idshop_Date_bookings = idshop_bookings.groupby('theDate')
        test= list()
        time_interval = 30
        time_point_number = (22-8)*60/time_interval + 1
        # theDate cannot be delete
        for theDate, item in idshop_Date_bookings:
            data_item = Tool.count_number(item, time_interval)
            test.append(list(data_item['Customer_Count']))

            # data_item = Tool.count_number_and_staff(item, time_interval)
            # test.append(data_item)
        
        # 填充子数组
        max_length = max(len(sublist) for sublist in test)
        lengths = {len(arr) for arr in test}
        if len(lengths) > 1:
            data_padded = [sublist + [0] * (max_length - len(sublist)) for sublist in test]
            np_array = np.array(data_padded)
        else:
            np_array = np.array(test)
        time_point_number = int(time_point_number)
        # transposed_lst = np_array.T
        train_datas, fiveDays_predictions, y_true, history = Tool.new_LSTM_algorithm(np_array, time_point_number)
        
        array1 = np.array(fiveDays_predictions[0].flatten())
        array2 = np.array(y_true.flatten())

        # 计算对应索引元素的方差
        variances = np.var([array1, array2], axis=0)
        average_variances = sum(variances) / len(variances)
        print("对应索引的方差：", variances)
        print("对应索引的平均方差：", average_variances)
        # s=5
        # Tool.plot_last_s_days_datas(y_true, np_array, s, time_point_number)
        # Tool.plot_all_datas(train_datas, np_array)
        Tool.plot_prediction_data(train_datas, y_true, fiveDays_predictions, time_interval)
        Tool.plot_valLoss_and_trainLoss(history)
    else:
        print('no idshop')

show_single_shop_predicetion()


All_data = list()
train_loss = list()
val_loss = list()
All_idshop = data_bookings["bookings.idShop"].values
All_idshop = list(set(All_idshop))
def arrange_data_to_idshopandDate():
    for every_idshop in All_idshop:
        idshop = every_idshop
        idshop_bookings = data_bookings[data_bookings["bookings.idShop"] == idshop]
        idshop__Date_bookings = idshop_bookings.groupby('theDate')
        test= list()
        time_interval = 120
        # theDate cannot be delete
        for theDate, item in idshop__Date_bookings:
            data_item = Tool.count_number(item, time_interval)
            test.append(data_item['Customer_Count'].tolist())
        np_array = np.array(test)
        All_data.append(np_array)

# arrange_data_to_idshopandDate()

    # transposed_lst = np_array.T
    # train_datas, fiveDays_predictions, alldates_prediction, y_true, history = Tool.LSTM_algorithm(np_array)
    # train_loss.append(history.history['loss'])
    # val_loss.append(history.history['val_loss'])
    # Tool.plot_prediction_data(train_datas, y_true, fiveDays_predictions, alldates_prediction, time_interval)
    # Tool.plot_valLoss_and_trainLoss(history)


# error原因 shopid 372号 theDate 只有五天
# errorindex = All_idshop.index(372)
# train_datas, fiveDays_predictions, alldates_prediction, y_true, history = Tool.LSTM_algorithm(All_data[errorindex], errorindex+1)

def show_all_idshop_analysis():
    flag = list()
    finished = 0
    finished_idshop = list()
    lager_loss = {}
    group_loss = list()
    flag2 = 0
    for index, singledata in enumerate(All_data): 
        # if index < 500:
        #     continue
        if len(singledata) < 20:
            flag.append(All_idshop[index])
            continue
        if finished == 25:
            x = range(len(finished_idshop))
            x_labels = [str(i) for i in finished_idshop]
            # plt.plot(train_loss, label='Training Loss')
            # plt.plot(val_loss, label='Validation Loss')
            plt.scatter(x, group_loss, color='red', s=100, marker='o')
            plt.xticks(x, x_labels)
            plt.title('Model Loss')
            plt.xlabel('idshop')
            plt.ylabel('Loss')
            plt.legend()
            plt.show()
            finished_idshop = list()
            group_loss = list()
            finished = 0
            continue
        # if flag2 == 100:
        #     break
        train_datas, fiveDays_predictions, y_true, history = Tool.LSTM_algorithm(singledata)   
        # train_loss.append(history.history['loss'][-1])
        val_loss.append(history.history['val_loss'][-1])
        group_loss.append(history.history['val_loss'][-1])
        finished_idshop.append(All_idshop[index])
        # finished = finished + 1
        flag2 = flag2 + 1
        if history.history['val_loss'][-1] > 0.11:
            lager_loss[All_idshop[index]] = history.history['val_loss'][-1]

    print('This is little data idshop')
    print(flag)
    print('This is large loss')
    print(lager_loss)
    print('This is val loss')
    print(val_loss)
    min_value = min(val_loss)
    print('This is min loss')
    print(min_value)
    max_value = max(val_loss)
    print('This is max loss')
    print(max_value)
    average = sum(val_loss) / len(val_loss)
    print('This is average loss')
    print(average)

# show_all_idshop_analysis()
# This is little data idshop  372, 2756, 3209
# lager_loss idshop: {76: 0.13303536176681519, 87: 0.1195048838853836, 224: 0.11203956604003906, 355: 0.12384797632694244, 403: 0.11143536865711212}
# {2528: 0.11706706136465073, 2649: 0.13070152699947357, 2748: 0.15304706990718842, 2821: 0.12982308864593506, 2823: 0.115358866751194}
# {2850: 0.11072756350040436, 2888: 0.11059008538722992, 2895: 0.12686774134635925, 2912: 0.160801500082016, 3036: 0.11856989562511444}
# {2894: 0.11936739832162857,  3103: 0.20546425879001617, 3108: 0.11730967462062836, 3112: 0.12728309631347656, 3120: 0.1182393804192543, 3174: 0.1208585649728775,
# 3198: 0.14627912640571594, 3199: 0.12569092214107513, 1529: 0.11831740289926529}



# plt.title('Model Loss')
# plt.xlabel('idshop')
# plt.ylabel('Loss')
# plt.legend()
# plt.show()
