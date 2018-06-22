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
 
"""
Asynchronous Advantage Actor Critic (A3C) with discrete action space, Reinforcement Learning.

The Cartpole example.

View more on my tutorial page: https://morvanzhou.github.io/tutorials/

Using:
tensorflow 1.0
gym 0.8.0
"""

import multiprocessing
import threading
import tensorflow as tf
import numpy as np
import os
import shutil
import matplotlib.pyplot as plt


import pandas as pd
from rawdatasim import Game

MODEL_DIR = './model/'

GAME = 'CartPole-v0'
OUTPUT_GRAPH = True
LOG_DIR = './log'
N_WORKERS = multiprocessing.cpu_count()
MAX_GLOBAL_EP = 200000
GLOBAL_NET_SCOPE = 'Global_Net'
UPDATE_GLOBAL_ITER = 10
GAMMA = 0.95
ENTROPY_BETA = 0.001
LR_A = 0.000001    # learning rate for actor
LR_C = 0.00001    # learning rate for critic
GLOBAL_RUNNING_R = []
GLOBAL_EP = 0

df = pd.read_hdf('store.h5', 'data')
# action: 0: 좌, 1: 유지, 2: 우
NUM_ACTION = 3
DATA_WIDTH = 10
DATA_HIGHT = 1

game = Game(df,DATA_WIDTH,DATA_HIGHT)  # df, width, hight

N_S = DATA_WIDTH * 2 + 1
N_A = NUM_ACTION


class ACNet(object):
    def __init__(self, scope, globalAC=None):

        if scope == GLOBAL_NET_SCOPE:   # get global network
            with tf.variable_scope(scope):
                self.s = tf.placeholder(tf.float32, [None, N_S], 'S')
                self.a_params, self.c_params = self._build_net(scope)[-2:]
        else:   # local net, calculate losses
            with tf.variable_scope(scope):
                self.s = tf.placeholder(tf.float32, [None, N_S], 'S')
                self.a_his = tf.placeholder(tf.int32, [None, ], 'A')
                self.v_target = tf.placeholder(tf.float32, [None, 1], 'Vtarget')

                self.a_prob, self.v, self.a_params, self.c_params = self._build_net(scope)

                td = tf.subtract(self.v_target, self.v, name='TD_error')
                with tf.name_scope('c_loss'):
                    self.c_loss = tf.reduce_mean(tf.square(td))

                with tf.name_scope('a_loss'):
                    log_prob = tf.reduce_sum(tf.log(self.a_prob) * tf.one_hot(self.a_his, N_A, dtype=tf.float32), axis=1, keep_dims=True)
                    exp_v = log_prob * tf.stop_gradient(td)
                    entropy = -tf.reduce_sum(self.a_prob * tf.log(self.a_prob + 1e-10),
                                             axis=1, keep_dims=True)  # encourage exploration
                    self.exp_v = ENTROPY_BETA * entropy + exp_v
                    self.a_loss = tf.reduce_mean(-self.exp_v)

                with tf.name_scope('local_grad'):
                    self.a_grads = tf.gradients(self.a_loss, self.a_params)
                    self.c_grads = tf.gradients(self.c_loss, self.c_params)

            with tf.name_scope('sync'):
                with tf.name_scope('pull'):
                    self.pull_a_params_op = [l_p.assign(g_p) for l_p, g_p in zip(self.a_params, globalAC.a_params)]
                    self.pull_c_params_op = [l_p.assign(g_p) for l_p, g_p in zip(self.c_params, globalAC.c_params)]
                with tf.name_scope('push'):
                    self.update_a_op = OPT_A.apply_gradients(zip(self.a_grads, globalAC.a_params))
                    self.update_c_op = OPT_C.apply_gradients(zip(self.c_grads, globalAC.c_params))

    def _build_net(self, scope):
        w_init = tf.random_normal_initializer(0., 0.)

        with tf.variable_scope('critic'):
            cell_size = 512
            s = tf.expand_dims(self.s, axis=1,
                               name='timely_input')  # [time_step, feature] => [time_step, batch, feature]
            rnn_cell = tf.nn.rnn_cell.BasicLSTMCell(cell_size)
            self.init_state = rnn_cell.zero_state(batch_size=1, dtype=tf.float32)
            outputs, self.final_state = tf.nn.dynamic_rnn(cell=rnn_cell, inputs=s, initial_state=self.init_state,
                                                          time_major=True)
            cell_out = tf.reshape(outputs, [-1, cell_size], name='flatten_rnn_outputs')  # joined state representation
            l_c = tf.layers.dense(cell_out, 200, tf.nn.leaky_relu, kernel_initializer=w_init, name='lc')
            l_c1 = tf.layers.dense(l_c, 200, tf.nn.leaky_relu, kernel_initializer=w_init, name='lc1')
            l_c2 = tf.layers.dense(l_c1, 200, tf.nn.leaky_relu, kernel_initializer=w_init, name='lc2')
            v = tf.layers.dense(l_c2, 1, kernel_initializer=w_init, name='v')  # state value
        with tf.variable_scope('actor'):
            cell_out = tf.stop_gradient(cell_out, name='c_cell_out')
            l_a = tf.layers.dense(cell_out, 400, tf.nn.leaky_relu, kernel_initializer=w_init, name='la')
            l_a1 = tf.layers.dense(l_a, 400, tf.nn.leaky_relu, kernel_initializer=w_init, name='la1')
            l_a2 = tf.layers.dense(l_a1, 400, tf.nn.leaky_relu, kernel_initializer=w_init, name='la2')
            a_prob = tf.layers.dense(l_a2, N_A, tf.nn.softmax, kernel_initializer=w_init, name='ap')

        a_params = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, scope=scope + '/actor')
        c_params = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, scope=scope + '/critic')
        return a_prob, v, a_params, c_params

    def update_global(self, feed_dict):  # run by a local
        SESS.run([self.update_a_op, self.update_c_op], feed_dict)  # local grads applies to global net

    def pull_global(self):  # run by a local
        SESS.run([self.pull_a_params_op, self.pull_c_params_op])

    def choose_action(self, s, cell_state):  # run by a local
        prob_weights, cell_state = SESS.run([self.a_prob, self.final_state], feed_dict={self.s: s[np.newaxis, :], self.init_state: cell_state})
        action = np.random.choice(range(prob_weights.shape[1]),
                                  p=prob_weights.ravel())  # select action w.r.t the actions prob
        return action, cell_state


class Worker(object):
    def __init__(self, game, name, globalAC):
        self.game = game
        self.name = name
        self.AC = ACNet(name, globalAC)

    def work(self):
        global GLOBAL_RUNNING_R, GLOBAL_EP
        total_step = 1
        buffer_s, buffer_a, buffer_r = [], [], []
        while not COORD.should_stop() and GLOBAL_EP < MAX_GLOBAL_EP:
            action1_count = 0
            action2_count = 0
            action3_count = 0
            self.game.init_game()

            # observation = env.reset()
            data_offset = int(len(df) * (np.random.random_sample() / 1.3))
            s, reward, done1, bbb1, sss1, max, low = self.game._get_state_random(data_offset)
            #s = self.env.reset()
            ep_r = 0
            rnn_state = SESS.run(self.AC.init_state)  # zero rnn state at beginning
            keep_state = rnn_state


            while True:
                # if self.name == 'W_0':
                #     self.env.render()
                a, rnn_state_ = self.AC.choose_action(s, rnn_state)
                s_, r, done, bbb, sss, max, low = self.game.step(a)
                #observation_, reward, done, bbb, sss, max, low = game.step(action)

                if a == 0:
                    action1_count = action1_count + 1
                if a == 1:
                    action2_count = action2_count + 1
                if a == 2:
                    action3_count = action3_count + 1

                ep_r += r
                buffer_s.append(s)
                buffer_a.append(a)
                buffer_r.append(r)

                if total_step % UPDATE_GLOBAL_ITER == 0 or done:   # update global and assign to local net
                    if done:
                        v_s_ = 0   # terminal
                    else:
                        v_s_ = SESS.run(self.AC.v, {self.AC.s: s_[np.newaxis, :], self.AC.init_state: rnn_state_})[0, 0]
                    buffer_v_target = []
                    for r in buffer_r[::-1]:    # reverse buffer r
                        v_s_ = r + GAMMA * v_s_
                        buffer_v_target.append(v_s_)
                    buffer_v_target.reverse()

                    buffer_s, buffer_a, buffer_v_target = np.vstack(buffer_s), np.array(buffer_a), np.vstack(buffer_v_target)
                    feed_dict = {
                        self.AC.s: buffer_s,
                        self.AC.a_his: buffer_a,
                        self.AC.v_target: buffer_v_target,
                        self.AC.init_state: keep_state,
                    }
                    self.AC.update_global(feed_dict)

                    buffer_s, buffer_a, buffer_r = [], [], []
                    self.AC.pull_global()
                    keep_state = rnn_state_

                s = s_
                rnn_state = rnn_state_
                total_step += 1
                if done:
                    if len(GLOBAL_RUNNING_R) == 0:  # record running episode reward
                        GLOBAL_RUNNING_R.append(ep_r)
                    else:
                        GLOBAL_RUNNING_R.append(0.99 * GLOBAL_RUNNING_R[-1] + 0.01 * ep_r)

                    print(self.name + ' 게임횟수: %d 점수: %0.3f , %0.3f|| low %d, max %d | bbb: %d sss: %d diff: %d action[%d, %d, %d] = total %d '
                          %( GLOBAL_EP + 1, GLOBAL_RUNNING_R[-1], ep_r, low, max, bbb, sss, sss - bbb, action1_count,action2_count, action3_count, action1_count + action2_count + action3_count))
                    GLOBAL_EP += 1
                    if GLOBAL_EP % 300 == 0:
                        saver.save(SESS, 'model/A3C.ckpt', global_step=GLOBAL_EP)

                    break




if __name__ == "__main__":
    SESS = tf.Session()

    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)

    with tf.device("/cpu:0"):
        OPT_A = tf.train.RMSPropOptimizer(LR_A, name='RMSPropA')
        OPT_C = tf.train.RMSPropOptimizer(LR_C, name='RMSPropC')
        GLOBAL_AC = ACNet(GLOBAL_NET_SCOPE)  # we only need its params
        workers = []
        # Create worker
        for i in range(N_WORKERS):
            i_name = 'W_%i' % i   # worker name  # df, width, hight
            workers.append(Worker(Game(df,DATA_WIDTH,DATA_HIGHT),i_name, GLOBAL_AC))

        saver = tf.train.Saver(max_to_keep=5)

    COORD = tf.train.Coordinator()
    SESS.run(tf.global_variables_initializer())

    ckpt = tf.train.get_checkpoint_state(MODEL_DIR)
    if(ckpt != None):
        saver.restore(SESS, ckpt.model_checkpoint_path)


    if OUTPUT_GRAPH:
        if os.path.exists(LOG_DIR):
            shutil.rmtree(LOG_DIR)
        tf.summary.FileWriter(LOG_DIR, SESS.graph)

    worker_threads = []
    for worker in workers:
        job = lambda: worker.work()
        t = threading.Thread(target=job)
        t.start()
        worker_threads.append(t)
    COORD.join(worker_threads)

    plt.plot(np.arange(len(GLOBAL_RUNNING_R)), GLOBAL_RUNNING_R)
    plt.xlabel('step')
    plt.ylabel('Total moving reward')
    plt.show()