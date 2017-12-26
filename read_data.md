import tensorflow as tf
import numpy as np
tf.set_random_seed(777)  # for reproducibility

test_data  = [2.00E-05,	0.08191,	0.08187,	0.12283,	0.15557,	0.15551,	0.04669,	0.04665,	0.04385,	0.01228,	0.00778,	0.00778,	0.01625,	0.03485,	0.00014,	0.00029,	0.00045,	0.02073,	0.08227,	0.08227]
test_data_2 = [2.00E-05,	6.00E-05,	1.00E-05,	0.00097,	0.28328,	0.14975,	0.14975,	0.14975,	0.07298,	0.05727,	0.01574,	0.01613,	0.02375,	0.04284,	0.01111,	0.00096,	0.00052,	0.00101,	0.02411,	1.00E-05]

print("test_data", test_data, " ", len(test_data))

xy = np.loadtxt("C:\\Users\sec\PycharmProjects\MNIST\data.csv", delimiter=',', dtype=np.float32)
x_data = xy[:, 0:20]
y_data = xy[:, 20:21]

# Make sure the shape and data are OK
#print(x_data.shape, x_data, len(x_data))
#print(y_data.shape, y_data)

# placeholders for a tensor that will be always fed.
X = tf.placeholder(tf.float32, shape=[None, 20])
Y = tf.placeholder(tf.float32, shape=[None, 1])

W = tf.Variable(tf.random_normal([20, 1]), name='weight')
b = tf.Variable(tf.random_normal([1]), name='bias')

# Hypothesis
hypothesis = tf.matmul(X, W) + b

# Simplified cost/loss function
cost = tf.reduce_mean(tf.square(hypothesis - Y))

# Minimize
optimizer = tf.train.GradientDescentOptimizer(learning_rate=1e-5)
train = optimizer.minimize(cost)

# Launch the graph in a session.
sess = tf.Session()
# Initializes global variables in the graph.
sess.run(tf.global_variables_initializer())




for step in range(len(x_data)):
    cost_val, hy_val, _ = sess.run(
        [cost, hypothesis, train], feed_dict={X: x_data, Y: y_data})
    if step % 10 == 0:
        print(step, "Cost: ", cost_val, "\nPrediction:\n", hy_val)

print("Your score will be ", sess.run(hypothesis, feed_dict={X: [test_data]}))

print("Your score will be_@ ", sess.run(hypothesis, feed_dict={X: [test_data_2]}))
