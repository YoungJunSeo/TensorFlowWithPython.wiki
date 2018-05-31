https://keon.io/deep-q-learning/

http://ishuca.tistory.com/400

http://surpassing.tistory.com/851?category=725492

Gym

http://ishuca.tistory.com/390?category=669345

Study


https://keon.io/deep-q-learning/

https://www.mindmeister.com/ko/812276967/_

https://youtu.be/OQQ-W_63UgQ

Cuda toolkit 8.0

https://developer.nvidia.com/cuda-80-ga2-download-archive
https://developer.nvidia.com/cuda-toolkit-archive

Install Python
version over 3.6

pip install tensorflow-gpu

pip3 install tensorflow-gpu

Install PyQt5

(1) 윈도우 커맨드 창을 켠다

(2) 'cd C:\Users\사용자명\AppData\Local\Programs\Python\Python36\Scripts'를 입력한다.

(3) 'pip install PyQt5' 입력

(4) 'pip install PyQt5-tools' 입력

C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python35-32\Lib\site-packages
경로에 들어가면 desinger.exe 파일이 있다.

>> 예제로 배우는 Python 프로그래밍
https://opentutorials.org/module/544


Install Pycham   >>> 
https://wikidocs.net/3522


Install anaconda on Windows   >>>  have to 32bit python

https://www.continuum.io/downloads

conda update conda

conda install tensorflow-gpu

conda create -n TensorFlow python=3.5


pip3 --cert d:\****.crt --proxy https://***.***.***.***:*** install tensorflow-gpu




Install Python on Windows


Install PyQt5

https://www.riverbankcomputing.com/software/pyqt/download

pip3 install pyqt5


Install cuda toolkit version 8


and cuDDN install

https://developer.nvidia.com/cudnn


>> youtube 

https://youtu.be/BS6O0zOGX4E

>>https://github.com/hunkim/DeepLearningZeroToAll

https://www.coursera.org/learn/machine-learning

http://holehouse.org/mlclass/




>>>>>>>>>>
import numpy as np
import pandas as pd
import random

import matplotlib.pyplot as plt
import matplotlib.patches as patches

Max_count = 3600
b_max = 3

class Game:
    def __init__(self, df, width, hight):
        self.df = df
        self.action_count = 0
        self.gameover = False
        self.data_width = width
        self.data_height = hight
        self.start_point = 0
        self.now_data = 0
        self.len_data = len(df)
        self.data_now = pd.DataFrame()
        self.data_form = pd.DataFrame()
        self.data_form = pd.concat([self.data_form, df])
        self.position = -1
        self.now_value = -1
        self.sss_value = -1
        self.av_value = -1
        self.a_value = 0
        self.b_value = 0
        self.data_offset_flag = -1
        self.bbb_flag = -1
        self.action_state = -1
        self.value_center = 0
        self.b_count = 1

        #self.cost_df = pd.DataFrame(np.full((self.data_height, 1), 0), columns=['cost'])
        self.cost_value = []
        self._reset_cost_value()

    def reset(self):
        print("reset")



    def _reset_cost_value(self):
        self.cost_value.clear()
        for i in range(self.data_height):
            self.cost_value.append(0)

    def init_game(self):
        self._reset_cost_value()
        self.position = -1
        self.now_value = -1
        self.av_value = -1
        self.a_value = 0
        self.b_value = 0
        self.action_state = -1
        self.sss_value = -1
        self.data_offset_flag = -1
        self.bbb_flag = -1
        self.action_count = 0
        self.value_center = 0
        self.b_count = 1




    def _get_state_random(self, data_offset):
        if self.data_offset_flag == -1:
            self.start_point = data_offset
            self.data_offset_flag = 1

        return self.step(1)

    def step(self, action):


        self.av_value = np.array(self.data_form.iloc[self.start_point + self.data_height, 0:1])
        self.b_value = np.array(self.data_form.iloc[self.start_point + self.data_height, 1:2])
        self.a_value = np.array(self.data_form.iloc[self.start_point + self.data_height, 2:3])

        if self.action_count > Max_count and self.value_center <= 0:
            action = 2

        if self.now_value != -1 and ((self.b_value - self.now_value)/self.av_value) * 100 < -1:
            action = 2

        if(action == 0) :
            self.gameover = False
            del self.cost_value[0]
            self.b_count = self.b_count + 1
            if self.now_value != -1:
                self.now_value = (((self.now_value * (self.b_count - 1)) + self.a_value) ) / self.b_count
            else:
                self.now_value = self.a_value
        elif(action == 1) :
            self.gameover = False
            del self.cost_value[0]
        elif(action == 2):
            self.gameover = True
            self.start_point = 0
            del self.cost_value[0]
            self.sss_value = self.b_value


        if action == 2 and self.now_value == -1:
            reward = -1000000
            if self.bbb_flag != 1:
                reward = -2000000
            #print("self.now_value = ", self.now_value, "action = ", action )
        elif self.bbb_flag == 1 and action == 0 and self.now_value != -1 and self.b_count > b_max:
            reward = -1000
            #print("self.now_value = ", self.now_value, "action = ", action)
        elif self.action_state == action == 0 or self.action_state == action == 2:
            reward = -1
        elif self.action_state == action == 1 and self.now_value == -1:
            reward = self.b_value - self.now_value
            reward = (reward / self.av_value)
        elif action == 2 and self.now_value != -1:
            reward = ((self.sss_value - self.now_value) - (self.av_value * 0.001)) / self.av_value
            reward = reward * 1000000
        else:
            reward = 0

        if(len(self.data_form) <= self.start_point + self.data_height + 100):
            action = 2
            self.gameover = True



        reward = float(reward)

        self.action_state = action
        if action == 0:
            self.bbb_flag = 1

        #print("self.b_value = ", self.b_value , "self.a_value = ", self.a_value, " self.now_value = ", self.now_value, "reward = ", reward,"action = ", action)
        if self.now_value != -1:
            self.value_center = float((self.b_value - self.now_value) / self.av_value) * 1000000
        else:
            self.value_center = 0

        self.cost_value.append(self.value_center)
       # print(" self.now_value = ",self.now_value," self.b_value = ",self.b_value," reward = ",reward)
        state_L = self.data_form.iloc[self.start_point: self.start_point + self.data_height, 14-self.data_width:14]
        state_R = self.data_form.iloc[self.start_point: self.start_point + self.data_height, 14:14+self.data_width]
        state_L = pd.DataFrame(np.array(state_L))
        state_R = pd.DataFrame(-np.array(state_R))

        state = np.array(pd.concat([state_L, pd.DataFrame(self.cost_value), state_R],axis=1))
        state = state.transpose()

        #state = np.reshape(state, (self.data_width, self.data_height))

        self.start_point = self.start_point + 1
        self.action_count = self.action_count + 1

        return state, reward, self.gameover, self.now_value, self.sss_value