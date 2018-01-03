# Lab 6 Softmax Classifier
import tensorflow as tf
import numpy as np
tf.set_random_seed(777)  # for reproducibility

# Predicting animal type based on various features
#xy = np.loadtxt("C:\\Users\sec\PycharmProjects\MNIST\data-04-zoo.csv", delimiter=',', dtype=np.float32)
#x_data = xy[:, 5:-2]
#y_data = xy[:, [-1]]
#nb_classes = 6  # 0 ~ 6

xy = np.loadtxt("C:\\Users\sec\PycharmProjects\MNIST\inverse_2017-12-26.csv", delimiter=',', dtype=np.float32)
x_data = xy[:, 5:15]
y_data = xy[:, 21:22]
nb_classes = 3  # 0 ~ 2

print(x_data.shape, y_data.shape)


X = tf.placeholder(tf.float32, [None, 10])
Y = tf.placeholder(tf.int32, [None, 1])  # 0 ~ 6

Y_one_hot = tf.one_hot(Y, nb_classes)  # one hot
print("one_hot", Y_one_hot)
Y_one_hot = tf.reshape(Y_one_hot, [-1, nb_classes])
print("reshape", Y_one_hot)


W1 = tf.Variable(tf.random_normal([10, 30]), name='weight1')
b1 = tf.Variable(tf.random_normal([30]), name='bias1')
layer1 = tf.sigmoid(tf.matmul(X, W1) + b1)

W2 = tf.Variable(tf.random_normal([30, 240]), name='weight2')
b2 = tf.Variable(tf.random_normal([240]), name='bias2')
layer2 = tf.sigmoid(tf.matmul(layer1, W2) + b2)

W3 = tf.Variable(tf.random_normal([240, 30]), name='weight3')
b3 = tf.Variable(tf.random_normal([30]), name='bias3')
layer3 = tf.sigmoid(tf.matmul(layer2, W3) + b3)

W4 = tf.Variable(tf.random_normal([30, nb_classes]), name='weight4')
b4 = tf.Variable(tf.random_normal([nb_classes]), name='bias4')

hypothesis = tf.sigmoid(tf.matmul(layer3, W4) + b4)



cost = -tf.reduce_mean(Y_one_hot * tf.log(hypothesis) + (1 - Y_one_hot) * tf.log(1 - hypothesis))

optimizer = tf.train.AdamOptimizer(learning_rate=0.01).minimize(cost)

prediction = tf.argmax(hypothesis, 1)
correct_prediction = tf.equal(prediction, tf.argmax(Y_one_hot, 1))
accuracy = tf.reduce_mean(tf.cast(correct_prediction, tf.float32))


# Launch graph
with tf.Session() as sess:
    sess.run(tf.global_variables_initializer())


    for step in range(10000):
        sess.run(optimizer, feed_dict={X: x_data, Y: y_data})
        if step % 10 == 0:
            loss, acc = sess.run([cost, accuracy], feed_dict={X: x_data, Y: y_data})
            print("Step: {:5}\tLoss: {:.3f}\tAcc: {:.2%}".format(
                step, loss, acc))

    # Let's see if we can predict
    pred = sess.run(prediction, feed_dict={X: x_data})
    # y_data: (N,1) = flatten => (N, ) matches pred.shape
    for p, y in zip(pred, y_data.flatten()):
        print("[{}] Prediction: {} True Y: {}".format(p == int(y), p, int(y)))