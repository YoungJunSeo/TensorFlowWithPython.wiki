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

# 장애물 회피 게임 즉, 자율주행차:-D 게임을 구현합니다.
import numpy as np
import pandas as pd
import random

import matplotlib.pyplot as plt
import matplotlib.patches as patches


class Game:
    def __init__(self, df, size):
        self.df = df
        self.size = size
        self.gameover = False
        self.data_width = 23
        self.data_height = 10
        self.now_data = 0
        self.len_data = len(df)
        self.data_form = pd.DataFrame()
        self.data_form = pd.concat([self.data_form, df])



    def _get_state(self, start):
        state = np.zeros((self.data_width, self.data_height))
        state_now = pd.DataFrame(np.zeros((self.data_height, 1)))
        state_L = self.data_form.iloc[start: start + self.data_height, 3:14]
        state_R = self.data_form.iloc[start: start + self.data_height, 14:25]

        state = pd.concat([state_L, state_now, state_R],axis = 1)

        print(state)
        return state





    def step(self, action):

        if(action == 2) :
            self.gameover = True

        reward = 0
        start = 0


        return self._get_state(start), reward, self.gameover
