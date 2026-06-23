clear

r = linspace(3,4,5000);
iterations = 1000;
last = 100;

x = 0.5*ones(size(r));

figure; hold on

for i = 1:iterations
    x = r .* x .* (1 - x);
    if i > (iterations-last)
        plot(r,x,'.b','MarkerSize',2)
    end
end

xlabel('r')
ylabel('x')
title('Logistic Map Bifurcation Diagram')