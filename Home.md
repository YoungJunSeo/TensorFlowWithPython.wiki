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


# -*- coding: utf-8 -*-
import tensorflow as tf
import gym
import numpy as np
import random as ran
import dqn as network


tf.app.flags.DEFINE_boolean("train", False, "학습모드. 게임을 화면에 보여주지 않습니다.")
FLAGS = tf.app.flags.FLAGS

env = gym.make('CartPole-v0')

# 꺼내서 사용할 리플레이 갯수
REPLAY = 10
# 리플레이를 저장할 리스트
REPLAY_MEMORY = []
# 미니배치
MINIBATCH = 50

INPUT = env.observation_space.shape[0]
OUTPUT = env.action_space.n

# 하이퍼파라미터
LEARNING_LATE = 0.001
NUM_EPISODE = 10000
e = 0.1
DISCOUNT = 0.9
rList = []




def get_copy_var_ops(*, dest_scope_name: str, src_scope_name: str):
    op_holder = []

    src_vars = tf.get_collection(
        tf.GraphKeys.TRAINABLE_VARIABLES, scope=src_scope_name)
    dest_vars = tf.get_collection(
        tf.GraphKeys.TRAINABLE_VARIABLES, scope=dest_scope_name)

    for src_var, dest_var in zip(src_vars, dest_vars):
        op_holder.append(dest_var.assign(src_var.value()))

    return op_holder


# 미니배치를 이용한 학습
def replay_train(DQN, train_DQN, replay_memory, replay):
    for sample in ran.sample(replay_memory, replay):
        state, action, reward, next_state, done = sample
        Q = DQN.predict(state)
        # DQN 알고리즘으로 학습
        if done:
            Q[0, action] = -100
        else:
            Q[0, action] = reward + DISCOUNT * np.max(train_DQN.predict(next_state))

        DQN.update(np.reshape(state, [1, DQN.input_size]), Q)



def train():
    print("train")
    with tf.Session() as sess:
        # mainDQN 이라는 DQN 클래스 생성
        mainDQN = network.DQN(sess, INPUT, OUTPUT, name="main")
        targetDQN = network.DQN(sess, INPUT, OUTPUT, name="target")

        # Tensorflow 변수 저장
        saver = tf.train.Saver()

        # 변수 초기화
        sess.run(tf.global_variables_initializer())

        ckpt_flag = 0

        ckpt = tf.train.get_checkpoint_state('model')
        if ckpt != None:
            saver.restore(sess, ckpt.model_checkpoint_path)
            print("read_ckpt")
            ckpt_flag = 1

        # initial copy q_net -> target_net
        copy_ops = get_copy_var_ops(dest_scope_name="target",
                                    src_scope_name="main")
        sess.run(copy_ops)

        for step in range(NUM_EPISODE):

            State = env.reset()
            e = 1. / ((step / 10) + 1)
            rall = 0
            done = False
            count = 0

            while not done and count < 5000:
                #env.render()
                count += 1
                # e-greedy 를 사용하여 action값 구함
                if e > np.random.rand(1) and ckpt_flag == 0:
                    Action = env.action_space.sample()
                else:
                    Action = np.argmax(mainDQN.predict(State))

                # action을 취함
                Next_State, Reward, done, _ = env.step(Action)

                # state, action, reward, next_state, done 을 메모리에 저장
                REPLAY_MEMORY.append([State, Action, Reward, Next_State, done])

                # 메모리에 50000개 이상의 값이 들어가면 가장 먼저 들어간 것부터 삭제
                if len(REPLAY_MEMORY) > 50000:
                    del REPLAY_MEMORY[0]

                rall += Reward
                State = Next_State

            # 10 번의 스탭마다 미니배치로 학습
            if step % 10 == 0:
                for _ in range(MINIBATCH):
                    replay_train(mainDQN, targetDQN, REPLAY_MEMORY, REPLAY)

            if step % 100 == 0:
                print("update network")
                copy_ops = get_copy_var_ops(dest_scope_name="target",
                                            src_scope_name="main")
                sess.run(copy_ops)

            if step % 200 == 0:
                print("saver.save")
                saver.save(sess, 'model/cartpole_dqn.ckpt', global_step=step)

            rList.append(rall)
            print("Episode {} finished after {} timesteps with r={}. Running score: {}".format(step, count, rall,
                                                                                               np.mean(rList)))


def replay():
    print("replay")
    with tf.Session() as sess:
        # mainDQN 이라는 DQN 클래스 생성
        mainDQN = network.DQN(sess, INPUT, OUTPUT, name="main")

        # Tensorflow 변수 저장
        saver = tf.train.Saver()

        ckpt = tf.train.get_checkpoint_state('model')
        # 저장되어 있는 Tensorflow 변수 불러온다.
        saver.restore(sess, ckpt.model_checkpoint_path)

        for step in range(NUM_EPISODE):

            State = env.reset()

            rall = 0
            done = False
            count = 0

            while not done and count < 5000:
                env.render()
                count += 1

                # action을 취함
                Action = np.argmax(mainDQN.predict(State))
                Next_State, Reward, done, _ = env.step(Action)

                # state, action, reward, next_state, done 을 메모리에 저장
                REPLAY_MEMORY.append([State, Action, Reward, Next_State, done])

                State = Next_State

                # 메모리에 50000개 이상의 값이 들어가면 가장 먼저 들어간 것부터 삭제
                if len(REPLAY_MEMORY) > 50000:
                    del REPLAY_MEMORY[0]

                rall += Reward

            rList.append(rall)
            print("Episode {} finished after {} timesteps with r={}. Running score: {}".format(step, count, rall,
                                                                                               np.mean(rList)))



# 메인
def main():
    if FLAGS.train:
        train()
    else:
        replay()


if __name__ == '__main__':
    main()