KXWTYCQN2B7HYMGUKKUIYLTCPGUPE7GKCZ6DGYUJY7WPFDE2EOHP6LTFXF4QD3XP


https://tensorflow.blog/%EC%9C%88%EB%8F%84%EC%9A%B0%EC%A6%88%EC%97%90-%EC%95%84%EB%82%98%EC%BD%98%EB%8B%A4-%ED%85%90%EC%84%9C%ED%94%8C%EB%A1%9C%EC%9A%B0-%EC%84%A4%EC%B9%98%ED%95%98%EA%B8%B0/

https://medium.com/apache-mxnet/accelerating-deep-learning-on-cpu-with-intel-mkl-dnn-a9b294fb0b9

pip install —-pre mxnet-mkl

https://m.blog.naver.com/wideeyed/221160038616

https://gitlab.cs.washington.edu/xkcd/deeprl-tetris

https://media.readthedocs.org/pdf/filterpy/latest/filterpy.pdf

https://share.cocalc.com/share/7557a5ac1c870f1ec8f01271959b16b49df9d087/Kalman-and-Bayesian-Filters-in-Python/08-Designing-Kalman-Filters.ipynb?viewer=share

http://eyeofneedle.tistory.com/category/%EB%A8%B8%EC%8B%A0%EB%9F%AC%EB%8B%9D%20%EA%B9%8A%EC%9D%B4%20%ED%8C%8C%EA%B8%B0

http://goodtogreate.tistory.com/entry/%ED%95%99%EC%8A%B5-%EB%AA%A8%EB%8D%B8%EC%9D%98-%EC%9E%AC%EC%82%AC%EC%9A%A9-Transfer-Learning?category=620143

http://goodtogreate.tistory.com/entry/Saving-and-Restoring

http://eyeofneedle.tistory.com/24

https://blog.naver.com/townpharm/220959370280

https://steelkiwi.com/blog/an-example-of-a-simple-chat-written-in-aiohttp/

https://natureofcode.com/book/chapter-9-the-evolution-of-code/

https://medium.com/@erikhallstrm/using-the-tensorflow-multilayered-lstm-api-f6e7da7bbe40

https://tutorialedge.net/python/create-rest-api-python-aiohttp/

http://hugrypiggykim.com/2016/08/26/python-postgresql-django-rest-tensorflow-%EC%84%9C%EB%B9%84%EC%8A%A4-%EA%B0%9C%EB%B0%9C3/

http://aidev.co.kr/

https://www.edwith.org/bayesiandeeplearning/lecture/24678/


https://blog.metaflow.fr/tensorflow-how-to-freeze-a-model-and-serve-it-with-a-python-api-d4f3596b3adc

https://qiita.com/jiji_platform/items/268377c542706e6f44b1


http://www.makewith.co/page/project/979/story/2263/


https://tensorflowkorea.gitbooks.io/tensorflow-kr/


RuntimeWarning: invalid value encountered in less   p=prob_weights.ravel())
>>> self.log_policy = tf.log(tf.clip_by_value(self.policy, 1e-20, 1.0)) 


https://blog.miguelgrinberg.com/post/the-flask-mega-tutorial-part-i-hello-world

https://ratsgo.github.io/blog/categories/

http://bcho.tistory.com/1197?category=555440

https://shalabhsingh.github.io/Deep-RL-Flappy-Bird/

https://blog.naver.com/kimsjpk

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

from datetime import timezone, timedelta, datetime
import time

timestamp = time.time()
print("# timestamp를 찍어본다.")
print("time.time() => %f \n" % timestamp)

print("# timestamp를 datetime으로 변환한다.")
print("# 이 짓은 dt = datetime.now() 또는 dt = datetime.utcnow() 랑 똑같다.")
print("# 이경우 로컬 시간으로 출력 되긴 하는데 타임존 정보는 없다.")
dt = datetime.fromtimestamp(timestamp)
print("datetime.fromtimestamp(timestamp) => %s \n" % dt)

print("# datetime 생성시 timezone 정보를 넣어주면 timestamp를 해당 타임존에 맞는 시간으로 변환해 준다.")
print("# 이 짓은 dt = datetime.now(tz)랑 똑같다.")
utc_timezone = timezone.utc
dt_utc = datetime.fromtimestamp(timestamp, utc_timezone)
print("datetime.fromtimestamp(timestamp, utc_timezone) => %s " % dt_utc)
tz = timezone(timedelta(hours=9))
dt_9 = datetime.fromtimestamp(timestamp, tz)
print("datetime.fromtimestamp(timestamp, 9_timezone) => %s \n" % dt_9)

print("# 어쨋든 타임존 설정이 되어있는 datetime의 경우 쉽게 로컬 타임존을 찍을 수 있다.")
dttz = dt_utc = datetime.fromtimestamp(timestamp, timezone.utc)
print("datetime.astimezone() => %s \n" % dttz.astimezone())

print("# 결론 : datetime 생성시에 timezone 넣는걸 습관 화 하면 timezone 변환은 astimezone()으로 쉽게 사용할 수 있다.")
dt = datetime.now(timezone.utc)
print("dt = datetime.now(timezone.utc) => %s" % dt)
print("dt.astimezone() => %s" % dt.astimezone())
tz = timezone(timedelta(hours=7))
print("dt.astimezone(7_timezone) => %s" % dt.astimezone(tz))

>>>>



'''
version 0.3
'''

import numpy as np
import pandas as pd
import random

import matplotlib.pyplot as plt
import matplotlib.patches as patches

Max_attack = 100
Max_count = 10000
Limit_Percent = 1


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
        self.bids_volume = 0
        self.asks_volume = 0
        self.bids_asks_via = 0
        self.inverse_av_value = -1
        self.inverse_a_value = 0
        self.inverse_b_value = 0
        self.inverse_bids_volume = 0
        self.inverse_asks_volume = 0
        self.inverse_bids_asks_via = 0

        self.data_offset_flag = -1
        self.bbb_flag = -1
        self.action_state = -1
        self.value_center = 0
        self.value_max = 0
        self.value_low = 0
        self.attack_count = 0

        #self.cost_df = pd.DataFrame(np.full((self.data_height, 1), 0), columns=['cost'])
        self.cost_value = []
        self._reset_cost_value()
        self.total_state = []
        self.Virtical_total_state = []

    def reset(self):
        print("reset")

    def reset_start_point(self, data_offset):
        self.start_point = data_offset
        # print("start_point = ", self.start_point)

    def _reset_cost_value(self):
        self.cost_value.clear()
        for i in range(1):
            self.cost_value.append(0)

    def init_game(self):
        self._reset_cost_value()
        self.position = -1
        self.now_value = -1
        self.av_value = -1
        self.a_value = 0
        self.b_value = 0
        self.bids_volume = 0
        self.asks_volume = 0
        self.bids_asks_via = 0

        self.inverse_av_value = -1
        self.inverse_a_value = 0
        self.inverse_b_value = 0
        self.inverse_bids_volume = 0
        self.inverse_asks_volume = 0
        self.inverse_bids_asks_via = 0

        self.action_state = -1
        self.sss_value = -1
        self.data_offset_flag = -1
        self.bbb_flag = -1
        self.action_count = 0
        self.value_center = 0
        self.value_max = 0
        self.value_low = 0
        self.attack_count = 0
        self.total_state = []
        self.Virtical_total_state = []





    def _get_state_random(self, data_offset):
        if self.data_offset_flag == -1:
            self.start_point = data_offset
            self.data_offset_flag = 1
            first_state, total, reward, done1, bbb1, sss1, max, low  = self.step(1)

            self.total_state = np.zeros((self.data_width * 2 + 1, 1))
            first_state = np.array(first_state)
            self.total_state = first_state

            for i in range(self.data_height):
                self.total_state = np.vstack([self.total_state, first_state])

            self.total_state = np.array(self.total_state)

        return first_state, self.total_state.transpose().flatten()

    def step(self, action):
        self.av_value = np.array(self.data_form.iloc[self.start_point + 1, 0:1])
        self.b_value = np.array(self.data_form.iloc[self.start_point + 1, 1:2])
        self.a_value = np.array(self.data_form.iloc[self.start_point + 1, 2:3])
        self.bids_volume = np.array(self.data_form.iloc[self.start_point + self.data_height, 3:4])
        self.asks_volume = np.array(self.data_form.iloc[self.start_point + self.data_height, 4:5])
        self.bids_asks_via = np.array(self.data_form.iloc[self.start_point + self.data_height, 5:6])
  #      print(self.av_value, self.b_value, self.a_value)
        
     #   print("self.bids_volume = ", self.bids_volume, "self.asks_volume = ", self.asks_volume, "self.bids_asks_via = ", self.bids_asks_via)

        self.inverse_av_value = np.array(self.data_form.iloc[self.start_point + 1, 18:19])
        self.inverse_b_value = np.array(self.data_form.iloc[self.start_point + 1, 19:20])
        self.inverse_a_value = np.array(self.data_form.iloc[self.start_point + 1, 20:21])
        self.inverse_bids_volume = np.array(self.data_form.iloc[self.start_point + self.data_height, 21:22])
        self.inverse_asks_volume = np.array(self.data_form.iloc[self.start_point + self.data_height, 22:23])
        self.inverse_bids_asks_via = np.array(self.data_form.iloc[self.start_point + self.data_height, 23:24])
#        print(self.inverse_av_value, self.inverse_b_value, self.inverse_a_value)

 #       print("self.inv_bids_volume = ",self.inverse_bids_volume, "self.inv_asks_volume = ",self.inverse_asks_volume,"self.inv_bids_asks_via = ",self.inverse_bids_asks_via)


        if (self.value_max < self.b_value):
            self.value_max = self.b_value

        if (self.value_low >= self.b_value or self.value_low == 0):
            self.value_low = self.b_value

        if (len(self.data_form) <= self.start_point + self.data_height + 100):
            action = 1
            self.gameover = True

        if (action == 0):
            self.gameover = False
            del self.cost_value[0]
            self.attack_count = self.attack_count + 1
            if self.attack_count > 1:
                self.now_value = float(((self.now_value * ((self.attack_count - 1) / self.attack_count)) + (
                            self.a_value * (1 / self.attack_count))))
            else:
                self.now_value = self.a_value
                self.action_count = int(self.action_count / 3)

        elif (action == 1):
            self.gameover = True
            #print("self.start_point = ", self.start_point)
            del self.cost_value[0]
            self.sss_value = self.b_value

        reward = 0
        if action == 1 and self.now_value == -1:
            reward = -100000
            if self.bbb_flag != 1:
                reward = -100000
        elif self.bbb_flag == 1 and action == 0 and self.now_value != -1 and self.attack_count > Max_attack:
            if self.value_center < 0:
                reward = -10 * self.attack_count

        elif action == 1 and self.now_value != -1:
            reward = ((self.sss_value - self.now_value)) / self.av_value
            reward = reward * 100000000 * self.attack_count
        else:
            reward = 0

        reward = float(reward * 0.0001)

        self.action_state = action
        if action == 0:
            self.bbb_flag = 1

        #print("self.b_value = ", self.b_value , "self.a_value = ", self.a_value, " self.now_value = ", self.now_value, "reward = ", reward,"action = ", action)
        if self.now_value != -1:
            self.value_center = float((self.b_value - self.now_value) / self.av_value) * 1000
        else:
            self.value_center = 0

        #self.value_center = self.value_center + (self.bids_asks_via - 1.0) * 10

        self.cost_value.append(self.value_center)
       # print(" self.now_value = ",self.now_value," self.b_value = ",self.b_value," reward = ",reward)
        state_L = self.data_form.iloc[self.start_point: self.start_point + 1, 17-self.data_width:17]
        state_R = self.data_form.iloc[self.start_point: self.start_point + 1, 18:18+self.data_width - 1]
        state_L = pd.DataFrame(np.array(state_L))
        state_R = pd.DataFrame(-np.array(state_R))

        state = np.array(pd.concat([state_L, pd.DataFrame(self.cost_value), pd.DataFrame((self.bids_asks_via - 1.0)*10), state_R],axis=1))

        self.total_state = np.array(self.total_state)

        if len(self.total_state) < self.data_height:
            self.total_state = state
            for i in range(self.data_height):
                self.total_state = np.vstack([self.total_state, state])
            self.total_state = np.array(self.total_state)
        else:
            self.total_state = np.delete(self.total_state, 0, 0)
            self.total_state = np.vstack([self.total_state, state])
        self.Virtical_total_state = self.total_state.transpose()
        self.Virtical_total_state = self.Virtical_total_state.flatten()

        state = state.flatten()

        self.start_point = self.start_point + 1
        self.action_count = self.action_count + 1

        return state, self.Virtical_total_state, reward, self.gameover, self.now_value, self.sss_value, self.value_max, self.value_low





