import numpy as np 

class LinearRegressionScratch:
    def __init__(self, lr=0.01,epochs = 1000):
        self.lr = lr
        self.epochs = epochs 
        self.m = 0.0
        self.b = 0.0

    def fit(self,X,y):
        X = np.array(X,dtype = float).reshape(-1)
        y = np.array(y,dtype = float).reshape(-1)

        n = len(X)

        for _ in range(self.epochs):
            y_pred = self.m * X + self.b

            dm = ( -2 / n ) * np.sum(X * (y - y_pred))
            db = ( -2 / n ) * np.sum(y - y_pred)

            self.m -= self.lr * dm
            self.b -= self.lr * db
        
        return self

    def predict(self,X):
        X = np.array(X, dtype = float).reshape(-1)
        return self.m* X + self.b

    def mse(self,X,y):
        y_pred = self.predict(X)
        y = np.array(y,dtype = float).reshape(-1)
        return np.mean((y_pred - y )**2)

if __name__ == "__main__":
    X = [1,2,3,4,5]
    y = [3,5,7,9,11]

    model = LinearRegressionScratch(lr = 0.01, epochs = 5000)
    model.fit(X,y)

    print("Learned slope (m):", model.m)
    print("Learned intercept (b)", model.b)
    print("MSE:",model.mse(X,y))

    print("Prediction for X = 6", model.predict([6])[0])
