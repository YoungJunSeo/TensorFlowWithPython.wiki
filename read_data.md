import numpy as np

data_buff = []
data_buff_float = []

with open("C:\\Users\sec\PycharmProjects\MNIST\data\data.csv",'r') as f:
    data_line = f.readlines()

def sum(a,b):
    return a+b

cnt = 0

for line in data_line:
    data_buff =  np.asarray(line.split(','), dtype= np.float32)
    print(data_buff[0]," ",data_buff[1]," ",data_buff[2]," ",data_buff[3]," ",data_buff[4]," ",data_buff[0]+data_buff[1])
    cnt = cnt + 1