function y = softmax(x)
    ex = exp(x - max(x)); % オーバーフロー(NaN)防止
    y  = ex / sum(ex);
end