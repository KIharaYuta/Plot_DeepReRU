function [W1, W2, W3, W4, b1, b2, b3, b4] = DeepReLU(W1, W2, W3, W4, b1, b2, b3, b4, X, D, N)
    alpha = 0.01;
    
    for k = 1:N
        x  = reshape(X(:, :, k), 25, 1); 
        v1 = W1*x + b1;
        y1 = ReLU(v1);
        
        v2 = W2*y1 + b2;
        y2 = ReLU(v2);
        
        v3 = W3*y2 + b3;
        y3 = ReLU(v3);
        
        v  = W4*y3 + b4;
        y  = Softmax(v);

        d     = D(k, :)';
        delta = d - y; % 交差エントロピー誤差 + Softmax の勾配

        delta3 = (v3 > 0) .* (W4' * delta);
        delta2 = (v2 > 0) .* (W3' * delta3);
        delta1 = (v1 > 0) .* (W2' * delta2);
        
        % 重みとバイアスの更新
        W4 = W4 + alpha * delta  * y3';
        b4 = b4 + alpha * delta;
        
        W3 = W3 + alpha * delta3 * y2';
        b3 = b3 + alpha * delta3;
        
        W2 = W2 + alpha * delta2 * y1';
        b2 = b2 + alpha * delta2;
        
        W1 = W1 + alpha * delta1 * x';
        b1 = b1 + alpha * delta1;
    end
end