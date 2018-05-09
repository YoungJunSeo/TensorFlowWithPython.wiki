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
import pandas as pd
import numpy as np
import os
import pickle


df = pd.DataFrame(np.random.randn(10, 4), columns=list('ABCD')) # random df

# Using HDFStore
store = pd.HDFStore('store.h5')
store['coin'] = df  # save it

store.close()


df_read = pd.read_hdf('store.h5', 'coin')

print(df_read)




////////////////////////////////////////////////////////////////
# 알파고를 만든 구글의 딥마인드의 논문을 참고한 DQN 모델을 생성합니다.
# http://www.nature.com/nature/journal/v518/n7540/full/nature14236.html
import tensorflow as tf
import numpy as np
import random
from collections import deque


class DQN:
    # 학습에 사용할 플레이결과를 얼마나 많이 저장해서 사용할지를 정합니다.
    # (플레이결과 = 게임판의 상태 + 취한 액션 + 리워드 + 종료여부)
    REPLAY_MEMORY = 10000
    # 학습시 사용/계산할 상태값(정확히는 replay memory)의 갯수를 정합니다.
    BATCH_SIZE = 3
    # 과거의 상태에 대한 가중치를 줄이는 역할을 합니다.
    GAMMA = 0.90
    # 한 번에 볼 총 프레임 수 입니다.
    # 앞의 상태까지 고려하기 위함입니다.
    STATE_LEN = 3

    def __init__(self, session, state_size, n_action):
        self.session = session
        self.n_action = n_action
        self.state_size = state_size
        #self.height = height
        # 게임 플레이결과를 저장할 메모리
        self.memory = deque()
        # 현재 게임판의 상태
        self.state = None

        # 게임의 상태를 입력받을 변수
        # [게임판의 가로 크기, 게임판의 세로 크기, 게임 상태의 갯수(현재+과거+과거..)]
        self.input_X = tf.placeholder(tf.float32, [None, self.state_size, self.STATE_LEN])
        print(self.input_X)
        # 각각의 상태를 만들어낸 액션의 값들입니다. 0, 1, 2 ..
        self.input_A = tf.placeholder(tf.int64, [None])
        # 손실값을 계산하는데 사용할 입력값입니다. train 함수를 참고하세요.
        self.input_Y = tf.placeholder(tf.float32, [None])

        self.main_Q = self._build_network('main')
        self.cost, self.train_op = self._build_op()

        # 학습을 더 잘 되게 하기 위해,
        # 손실값 계산을 위해 사용하는 타겟(실측값)의 Q value를 계산하는 네트웍을 따로 만들어서 사용합니다
        self.target_Q = self._build_network('target')

    def _build_network(self, name):
        with tf.variable_scope(name):
            model = tf.layers.conv1d(self.input_X, 32, [2], padding='same', activation=tf.nn.relu)
            model = tf.contrib.layers.flatten(model)
            dense1 = tf.layers.dense(model, 512, activation=tf.nn.relu)
            dense2 = tf.layers.dense(dense1, 1024, activation=tf.nn.relu)
            dense3 = tf.layers.dense(dense2, 512, activation=tf.nn.relu)

            Q = tf.layers.dense(dense3, self.n_action, activation=None)
            #dense = tf.layers.dense(self.input_X, 16, activation=tf.nn.relu)
            #Q = tf.layers.dense(dense, self.n_action, activation=None)

        return Q

    def _build_op(self):
        # DQN 의 손실 함수를 구성하는 부분입니다. 다음 수식을 참고하세요.
        # Perform a gradient descent step on (y_j-Q(ð_j,a_j;θ))^2
        # 입력된 Action(self.input_A = Action)중 하나를 선정한다.
        one_hot = tf.one_hot(self.input_A, self.n_action, 1.0, 0.0)
        # main 네트워크에 하나의 action을 넣었을 경우의 생성된 Q값
        # self.Q == main 네트워크에 self.input_X 을 넣을 경우 발생하는 action 값
        # self.Q, one_hot 두개의 Action 값을 공하여 Q_value 생성
        Q_value = tf.reduce_sum(tf.multiply(self.main_Q, one_hot), axis=1)
        # >> 예측 한 값
        #Q_value = self.session.run(self.Q, feed_dict={self.input_X: self.state})
        # 예상한 값과 실제 결과(reward)의 차이가 없도록 해라
        cost = tf.reduce_sum(tf.square(self.input_Y - Q_value))
        train_op = tf.train.AdamOptimizer(1e-2).minimize(cost)

        return cost, train_op

    # refer: https://github.com/hunkim/ReinforcementZeroToAll/
    def update_target_network(self):
        print("타겟 업데이트")
        copy_op = []

        main_vars = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, scope='main')
        target_vars = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, scope='target')

        # 학습 네트웍의 변수의 값들을 타겟 네트웍으로 복사해서 타겟 네트웍의 값들을 최신으로 업데이트합니다.
        for main_var, target_var in zip(main_vars, target_vars):
            copy_op.append(target_var.assign(main_var.value()))

        self.session.run(copy_op)

    def get_action(self):
        Q_value = self.session.run(self.main_Q, feed_dict={self.input_X: [self.state]})
        action = np.argmax(Q_value[0])



        return action

    def init_state(self, state):

        # 현재 게임판의 상태를 초기화합니다. 앞의 상태까지 고려한 스택으로 되어 있습니다.
        state = [state for _ in range(self.STATE_LEN)]
        # axis=2 는 input_X 의 값이 다음처럼 마지막 차원으로 쌓아올린 형태로 만들었기 때문입니다.
        # 이렇게 해야 컨볼루션 레이어를 손쉽게 이용할 수 있습니다.
        # self.input_X = tf.placeholder(tf.float32, [None, width, height, self.STATE_LEN])
        self.state = np.stack(state, axis=1)



    def remember(self, state, action, reward, terminal):
        # 학습데이터로 현재의 상태만이 아닌, 과거의 상태까지 고려하여 계산하도록 하였고,
        # 이 모델에서는 과거 3번 + 현재 = 총 4번의 상태를 계산하도록 하였으며,
        # 새로운 상태가 들어왔을 때, 가장 오래된 상태를 제거하고 새로운 상태를 넣습니다.

        next_state = np.reshape(state, (self.state_size, 1))
        next_state = np.append(self.state[:, 1:], next_state, axis=1)
        # 플레이결과, 즉, 액션으로 얻어진 상태와 보상등을 메모리에 저장합니다.
        self.memory.append((self.state, next_state, action, reward, terminal))
        # 저장할 플레이결과의 갯수를 제한합니다.
        if len(self.memory) > self.REPLAY_MEMORY:
            self.memory.popleft()

        self.state = next_state

    def _sample_memory(self):
        sample_memory = random.sample(self.memory, self.BATCH_SIZE)

        state = [memory[0] for memory in sample_memory]
        next_state = [memory[1] for memory in sample_memory]
        action = [memory[2] for memory in sample_memory]
        reward = [memory[3] for memory in sample_memory]
        terminal = [memory[4] for memory in sample_memory]

        return state, next_state, action, reward, terminal

    def train(self):
        #print("train")
        # 게임 플레이를 저장한 메모리에서 배치 사이즈만큼을 샘플링하여 가져옵니다.
        state, next_state, action, reward, terminal = self._sample_memory()
        # 학습시 다음 상태를 타겟 네트웍에 넣어 target Q value를 구합니다
        # next_states는 4개의 상태 값을 입력 6줄 10개로 각각 입력
        target_Q_value = self.session.run(self.target_Q, feed_dict={self.input_X: next_state})
        # DQN 의 손실 함수에 사용할 핵심적인 값을 계산하는 부분입니다. 다음 수식을 참고하세요.
        # if episode is terminates at step j+1 then r_j
        # otherwise r_j + γ*max_a'Q(ð_(j+1),a';θ')
        # input_Y 에 들어갈 값들을 계산해서 넣습니다.
        Y = []
        for i in range(self.BATCH_SIZE):
            if terminal[i]:
                # 마지막 단계에서 reward 값을 Y에 저장한다.
                Y.append(-100)
            else:
                # 중간 단계에서 target_Q_value(다음 상태에서) 의 최고 값과 GAMMA 값을 곱하고 reward 값을 더한다.  >> DeeoMind
                Y.append(reward[i] + self.GAMMA * np.max(target_Q_value[i]))

        # 실질적인 train 영역  main network 영역에 input_X 적용하여 Q 값 산출
        # 산출된 Q 값과 input_A의 action 의 onehot 값을 곱하여, Q_Value 생성
        # >> state 상태에 따른 예측된 Action 과 실제 Action 값의 차를 구하고 이를 줄이기 위함
        # >> cost를 줄이기

        #print("run _ train_op")

        self.session.run(self.train_op,
                         feed_dict={
                             self.input_X: state,  # >> main network
                             self.input_A: action,
                             self.input_Y: Y   # >>
                         })


