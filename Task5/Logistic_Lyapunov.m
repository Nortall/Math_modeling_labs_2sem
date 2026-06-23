r = linspace(0,4,2000);
x = 0.5*ones(size(r));
lyap = zeros(size(r));

N = 5000;

for i = 1:N
    x = r .* x .* (1-x);
    lyap = lyap + log(abs(r .* (1 - 2*x)));
end

lyap = lyap / N;

figure
plot(r,lyap,'b','LineWidth', 2)
hold on
plot([0 4],[0 0],'r--','LineWidth', 2)
xlabel('r')
ylabel('Lyapunov Exponent')
title('Lyapunov Exponent of Logistic Map')
grid on