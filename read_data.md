import numpy as np

data_buff = []
data_buff_float = []

volume_data = []
x_data = []
y_data = []

with open("C:\\Users\sec\PycharmProjects\MNIST\data\data.csv",'r') as f:
    data_line = f.readlines()

for line in data_line:
    data_buff =  np.asarray(line.split(','), dtype= np.float32)

    volume_data = data_buff[0:20]
    x_data = data_buff[20:21]
    y_data = data_buff[21:22]

    print(volume_data)
    print(x_data)
    print(y_data)