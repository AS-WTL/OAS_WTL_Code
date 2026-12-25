clear;
clc;

%附录意识到WTL的好处
load('u_sigma.mat') 
W_WTL  = u_sigma(:,1);
I_WTL  = u_sigma(:,2);
O_WTL  = u_sigma(:,3);
t_WTL  = u_sigma(:,4);
TC_WTL = u_sigma(:,5);
W_NWTL = u_sigma(:,6);
I_NWTL = u_sigma(:,7);
O_NWTL  = u_sigma(:,8);
t_NWTL = u_sigma(:,9);
TC_NWTL = u_sigma(:,10);
%% u_sigma: 绘制等待时间
figure('Units','inches','Position',[1 1 4.8 3.0])
plot(W_WTL,'-o','LineWidth',2,'Color',[0.0745 0.6235 1]); hold on
plot(W_NWTL,'--s','LineWidth',2,'Color',[0.93 0.69 0.13]);

xlabel('{$\sigma_u$}','Interpreter','latex')

set(gca,...
    'XLim',[1 5],...
    'XTick',1:5,...
    'XTickLabel',{'4','8','12','16','20'},...
    'YLim',[12 28],...
    'YTick',12:4:28,...
    'FontName','Times New Roman',...
    'FontSize',24,...
    'LineWidth',1.2)

box on
set(gca,'Units','inches','Position',[0.70 0.85 3.85 1.93])
set(gcf,'PaperUnits','inches')
set(gcf,'PaperPositionMode','manual')
set(gcf,'PaperPosition',[0 0 4.8 3.0])
set(gcf,'PaperSize',[4.8 3.0])
print(gcf,'WaitTime_usigma.pdf','-dpdf','-painters')

%% u_sigma: 绘制空闲时间
figure('Units','inches','Position',[1 1 4.8 3.0])
plot(I_WTL,'-o','LineWidth',2,'Color',[0.0745 0.6235 1]); hold on
plot(I_NWTL,'--s','LineWidth',2,'Color',[0.93 0.69 0.13]);

xlabel('{$\sigma_u$}','Interpreter','latex')

set(gca,...
    'XLim',[1 5],...
    'XTick',1:5,...
    'XTickLabel',{'4','8','12','16','20'},...
    'YLim',[0 4],...
    'YTick',0:1:4,...
    'FontName','Times New Roman',...
    'FontSize',24,...
    'LineWidth',1.2)

box on
set(gca,'Units','inches','Position',[0.70 0.85 3.85 1.93])
set(gcf,'PaperUnits','inches')
set(gcf,'PaperPositionMode','manual')
set(gcf,'PaperPosition',[0 0 4.8 3.0])
set(gcf,'PaperSize',[4.8 3.0])
print(gcf,'IdleTime_usigma.pdf','-dpdf','-painters')

%% u_sigma: 绘制加班时间
figure('Units','inches','Position',[1 1 4.8 3.0])
plot(O_WTL,'-o','LineWidth',2,'Color',[0.0745 0.6235 1]); hold on
plot(O_NWTL,'--s','LineWidth',2,'Color',[0.93 0.69 0.13]);

xlabel('{$\sigma_u$}','Interpreter','latex')

set(gca,...
    'XLim',[1 5],...
    'XTick',1:5,...
    'XTickLabel',{'4','8','12','16','20'},...
    'YLim',[0 4],...
    'YTick',0:1:4,...
    'FontName','Times New Roman',...
    'FontSize',24,...
    'LineWidth',1.2)

box on
set(gca,'Units','inches','Position',[0.70 0.85 3.85 1.93])
set(gcf,'PaperUnits','inches')
set(gcf,'PaperPositionMode','manual')
set(gcf,'PaperPosition',[0 0 4.8 3.0])
set(gcf,'PaperSize',[4.8 3.0])
print(gcf,'OverTime_usigma.pdf','-dpdf','-painters')


%% u_sigma:
figure('Units','inches','Position',[1 1 4.8 3.0])
plot(t_WTL,'-o','LineWidth',2,'Color',[0.0745 0.6235 1]); hold on
plot(t_NWTL,'--s','LineWidth',2,'Color',[0.93 0.69 0.13]);

xlabel('{$\sigma_u$}','Interpreter','latex')

set(gca,...
    'XLim',[1 5],...
    'XTick',1:5,...
    'XTickLabel',{'4','8','12','16','20'},...
    'YLim',[1 5],...
    'YTick',1:1:5,...
    'FontName','Times New Roman',...
    'FontSize',24,...
    'LineWidth',1.2)

box on
set(gca,'Units','inches','Position',[0.70 0.85 3.85 1.93])
set(gcf,'PaperUnits','inches')
set(gcf,'PaperPositionMode','manual')
set(gcf,'PaperPosition',[0 0 4.8 3.0])
set(gcf,'PaperSize',[4.8 3.0])
print(gcf,'DivertionRate_usigma.pdf','-dpdf','-painters')


%% u_sigma: 绘制总成本
figure('Units','inches','Position',[1 1 4.8 3.0])

plot(TC_WTL,'-o','LineWidth',2,'Color',[0.0745 0.6235 1]); hold on
plot(TC_NWTL,'--s','LineWidth',2,'Color',[0.93 0.69 0.13]);

xlabel('{$\sigma_u$}','Interpreter','latex')

set(gca,...
    'XLim',[1 5],...
    'XTick',1:5,...
    'XTickLabel',{'4','8','12','16','20'},...
    'YLim',[45 75],...
    'YTick',45:10:75,...
    'FontName','Times New Roman',...
    'FontSize',24,...
    'LineWidth',1.2)

box on

set(gca,'Units','inches','Position',[0.70 0.85 3.85 1.93])

set(gcf,'PaperUnits','inches')
set(gcf,'PaperPositionMode','manual')
set(gcf,'PaperPosition',[0 0 4.8 3.0])
set(gcf,'PaperSize',[4.8 3.0])

print(gcf,'TotalCost_usigma.pdf','-dpdf','-painters')