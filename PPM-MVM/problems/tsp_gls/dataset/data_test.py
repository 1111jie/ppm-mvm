import pandas as pd
import numpy as np
from os import path

import sys
import numpy as np

'''' #导入所需的包
import numpy as np

#导入npy文件路径位置
test = np.load('./problems/tsp_aco/dataset/test20_dataset.npy')

print(test)


# 载入数据
df = pd.read_csv('eil51_tsp.txt', sep=" ", skiprows=6, header=None)
city = np.array(df[0][0:len(df)-1])  # 最后一行为EOF，不读入
city_name = city.tolist()
city_x = np.array(df[1][0:len(df)-1])
city_y = np.array(df[2][0:len(df)-1])
city_location = list(zip(city_x, city_y))
#print(city_location)
# 创建一个NumPy数组
arr1= np.array(city_location)
arr1 = arr1[:-1]
#arr1 = arr1 / 100.0

df2 = pd.read_csv('kroA100.txt', sep=" ", skiprows=6, header=None)
city = np.array(df2[0][0:len(df2)-1])  # 最后一行为EOF，不读入
city_name = city.tolist()
# print(city_name)
city_x = np.array(df2[1][0:len(df2)-1])
city_y = np.array(df2[2][0:len(df2)-1])
city_location = list(zip(city_x, city_y))
# 创建一个NumPy数组
arr2= np.array(city_location)
num_rows = arr2.shape[0]
# 将数组对半分
half_index = num_rows // 2
arr2, arr3 = np.split(arr2, [half_index])
arr2 = arr2 /100.0
arr3 = arr3 /100.0

df4 = pd.read_csv('rd100.txt', sep=" ", skiprows=6, header=None)
city = np.array(df4[0][0:len(df4)-1])  # 最后一行为EOF，不读入
city_name = city.tolist()
# print(city_name)
city_x = np.array(df4[1][0:len(df4)-1])
city_y = np.array(df4[2][0:len(df4)-1])
city_location = list(zip(city_x, city_y))
# 创建一个NumPy数组
arr4= np.array(city_location)
num_rows = arr4.shape[0]
# 将数组对半分
half_index = num_rows // 2
arr4, arr5 = np.split(arr4, [half_index])
arr4 = arr4 /10.0
arr5 = arr5 /10.0

# 将二维数组扩展为三维并连接成一个三维数组
combined_array = np.concatenate([np.expand_dims(arr1, axis=0), np.expand_dims(arr2, axis=0),np.expand_dims(arr3, axis=0),np.expand_dims(arr4, axis=0),np.expand_dims(arr5, axis=0)], axis=0)

# print(combined_array)
# print(type(combined_array),"size:",combined_array.size)


np.save('train50_dataset.npy',combined_array)
print(combined_array.shape)

test1 = np.load('train50_dataset.npy')
print(test1)
# print(type(test1),"size:",test1.size)
# print(test1.shape)
test2 = np.load('train200_dataset.npy')
print(test2)
print(test2.shape)'''

import numpy as np

#导入npy文件路径位置
test = np.load('/problems/tsp_aco/dataset_TSP/val20_dataset.npy')

print(test)
print(test.shape)
