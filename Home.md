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
from filterpy.kalman import KalmanFilter
import numpy as np
import matplotlib.pyplot as plt
import csv

class Kalman:
    f = KalmanFilter(dim_x=3, dim_z=1)

    f.x = np.array([[0.], [0.], [0.]])
    f.F = np.array([[1., 1., 1.], [0., 1., 1.], [0., 0., 1.]])
    f.H = np.array([[1., 0., 0.]])
    f.P *= 1000.
    f.P = np.array([[1000., 0., 0.], [0., 1000., 0.], [0., 0., 1000.]])
    f.R = 1
    f.R = np.array([[1.]])

    from filterpy.common import Q_discrete_white_noise
    f.Q = Q_discrete_white_noise(dim=3, dt=0.01, var=0.1)



kal = Kalman()

value = []
X0 = []
X1 = []
X2 = []
base = []
count = []
sum_value = []
sum_value2 = []
num = 0
first = 0
sum_low_pass = 0
sum_low_pass2 = 0
with open('A_rawdata_Action.csv', newline='') as csvfile:
    spamreader = csv.reader(csvfile, delimiter=',', quotechar='|')
    for row in spamreader:
        if first == 0:
            first = float(row[30])


        cTrade = float(row[30]) - first

        kal.f.predict()
        kal.f.update(cTrade)

        if sum_low_pass == 0:
            sum_low_pass = kal.f.x[1]

        if kal.f.x[1] < 0.1 and num > 50000:
            X0.append(kal.f.x[0])
            X1.append(kal.f.x[1])
            X2.append(kal.f.x[2])
            sum_low_pass = (sum_low_pass ) + (kal.f.x[1] * 0.001)
            sum_low_pass2 = (sum_low_pass2) + (kal.f.x[2] * 0.01)
            #sum_low_pass = (sum_low_pass) + (kal.f.x[1])
            value.append(float(row[3]))
            base.append(cTrade)
            count.append(num)
            sum_value.append(sum_low_pass)
            sum_value2.append(sum_low_pass2)

            if num > 120000:
                break

        num = num + 1

plt.figure(1)
plt.subplot(311)
plt.plot(count, value, 'b--')
plt.grid(True)

plt.subplot(312)
plt.plot(count, X0, 'r--', count, X1, 'g--')
plt.grid(True)

plt.subplot(313)
plt.plot(count, sum_value, 'b--',count, sum_value2, 'r--')
#plt.plot(count, X1, 'r--')
plt.grid(True)
plt.show()












