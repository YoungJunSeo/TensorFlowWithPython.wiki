
            start_value = self.b_value
            after_value = start_value
            after_start_point = self.start_point


            while start_value == after_value:
                after_value = np.array(self.data_form.iloc[after_start_point + 1, 1:2])
                after_start_point = after_start_point + 1

            # print(" after_start_point = ", after_start_point, "start_value = ", start_value," after_value = ", after_value, " diff = ",after_value - start_value)

            reward = ((self.sss_value - (self.now_value)-(after_value - start_value))) / self.av_value
            reward = reward * 100000000 * self.attack_count



https://medium.com/greedygame-engineering/an-elegant-way-to-run-periodic-tasks-in-python-61b7c477b679


https://github.com/tk2232/sac_discrete/blob/master/sac_discrete.py


https://talkingaboutme.tistory.com/entry/RL-Policy-Gradient-Algorithms

https://github.com/p-christ/Deep-Reinforcement-Learning-Algorithms-with-PyTorch/blob/master/agents/actor_critic_agents/SAC_Discrete.py

https://spinningup.openai.com/en/latest/algorithms/sac.html#background

https://ai.googleblog.com/2019/01/soft-actor-critic-deep-reinforcement.html

https://towardsdatascience.com/learning-to-drive-smoothly-in-minutes-450a7cdb35f4

https://github.com/leejaymin/TensorFlowLecture

https://excelsior-cjh.tistory.com/176?category=940399

https://excelsior-cjh.tistory.com/161

https://ishuca.tistory.com/category/Hvass-Lab%20:%20TensorFlow%20Tutorials?page=2

http://spinningup.openai.com/en/latest/

https://medium.com/@chingxi720/tensorflow-sessions-and-graphs-426e5f3f82ba

https://github.com/Achronus/Machine-Learning-101

https://naifmehanna.com/2019-02-27-scaling-a3c-multiple-machines-tensorflowjs/

https://engineering.taboola.com/deep-multi-task-learning-3-lessons-learned/

https://engineering.taboola.com/more-than-one-graph-code-reuse-in-tensorflow/

https://bretahajek.com/2017/04/importing-multiple-tensorflow-models-graphs/

https://stackoverflow.com/questions/37596333/tensorflow-store-training-data-on-gpu-memory

https://github.com/tensorflow/tensorflow/blob/master/tensorflow/tools/graph_transforms/README.md

https://medium.com/tensorflow/introducing-tensorflow-data-validation-data-understanding-validation-and-monitoring-at-scale-d38e3952c2f0

https://www.tensorflow.org/guide/graphs


https://excelsior-cjh.tistory.com/179


https://goodtogreate.tistory.com/entry/%ED%95%99%EC%8A%B5-%EB%AA%A8%EB%8D%B8%EC%9D%98-%EC%9E%AC%EC%82%AC%EC%9A%A9-Transfer-Learning

https://github.com/lutzroeder/netron


https://blog.metaflow.fr/tensorflow-how-to-freeze-a-model-and-serve-it-with-a-python-api-d4f3596b3adc



https://flask-restplus.readthedocs.io/en/stable/


https://datascienceschool.net/view-notebook/5cbab09d777841f591a67928d7043f51/



<Anaconda install>

https://repo.continuum.io/archive/index.html


conda update -n base conda
conda update --all
conda install tensorflow-gpu



conda install pytables
conda install hdf5
python setup.py install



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


from pywinauto import application
import time
import subprocess

def autorun():
    app = application.Application()
  
autorun()

time.sleep(30)

def run_Creon_Server():
    state = subprocess.call(" python Creon_Server.py 1", shell=True)
    return state

while run_Creon_Server() != 0 :
    time.sleep(2)
    print("Process finish state ")



