clear; clc;

r = 3;        % growth parameter
x(1) = 0.1;     % initial condition
N = 200;        % number of iterations

for n = 1:N-1
    x(n+1) = r * x(n) * (1 - x(n));
end

figure;
plot(1:N, x, 'o-')
xlabel('Iteration n')
ylabel('x_n')
title(['Logistic Map Time Series (r = ', num2str(r), ')'])
grid on