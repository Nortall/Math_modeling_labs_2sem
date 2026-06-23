r = 3.7;
f = @(x) r*x.*(1-x);

x = linspace(0,1,500);

figure
plot(x,f(x),'b','LineWidth',2)
hold on
plot(x,x,'k--')

x0 = 0.2;
for i=1:150
    x1 = f(x0);
    plot([x0 x0],[x0 x1],'r')
    plot([x0 x1],[x1 x1],'r')
    x0 = x1;
end

xlabel('x_n')
ylabel('x_{n+1}')
title('Cobweb Diagram of Logistic Map')
grid on