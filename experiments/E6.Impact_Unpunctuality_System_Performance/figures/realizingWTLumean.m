clear;
clc;

%附录意识到WTL的好处
load('u_mean.mat') 
TC_WTL  = u_mean(:,1);
W_WTL  = u_mean(:,2);
I_WTL  = u_mean(:,3);
O_WTL  = u_mean(:,4);
t_WTL  = u_mean(:,5);
TC_NWTL  = u_mean(:,6);
W_NWTL = u_mean(:,7);
I_NWTL = u_mean(:,8);
O_NWTL  = u_mean(:,9);
t_NWTL = u_mean(:,10);
%%
%% u_mean: 绘制等待时间
figure('Units','inches','Position',[1 1 4.8 3.0])

plot(W_WTL,'-o','LineWidth',2,'Color',[0.0745 0.6235 1]); hold on
plot(W_NWTL,'--s','LineWidth',2,'Color',[0.93 0.69 0.13]);

xlabel('{$\mu_u$}','Interpreter','latex')

lgd = legend({'schedule of WTL','schedule of NWTL'},...
    'Location','northeast',...
    'FontName','Times New Roman',...
    'FontSize',18,...
    'Interpreter','latex',...
    'Box','off');

set(gca,...
    'XLim',[1 5],...
    'XTick',1:5,...
    'XTickLabel',{'-10','-5','0','5','10'},...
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

print(gcf,'WaitTime_umean.pdf','-dpdf','-painters')
%% u_mean: 绘制空闲时间
figure('Units','inches','Position',[1 1 4.8 3.0])
plot(I_WTL,'-o','LineWidth',2,'Color',[0.0745 0.6235 1]); hold on
plot(I_NWTL,'--s','LineWidth',2,'Color',[0.93 0.69 0.13]);

xlabel('{$\mu_u$}','Interpreter','latex')

set(gca,...
    'XLim',[1 5],...
    'XTick',1:5,...
    'XTickLabel',{'-10','-5','0','5','10'},...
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
print(gcf,'IdleTime_umean.pdf','-dpdf','-painters')

%% u_mean: 绘制加班时间
figure('Units','inches','Position',[1 1 4.8 3.0])
plot(O_WTL,'-o','LineWidth',2,'Color',[0.0745 0.6235 1]); hold on
plot(O_NWTL,'--s','LineWidth',2,'Color',[0.93 0.69 0.13]);

xlabel('{$\mu_u$}','Interpreter','latex')

set(gca,...
    'XLim',[1 5],...
    'XTick',1:5,...
    'XTickLabel',{'-10','-5','0','5','10'},...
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
print(gcf,'OverTime_umean.pdf','-dpdf','-painters')


%% u_mean:
figure('Units','inches','Position',[1 1 4.8 3.0])
plot(t_WTL,'-o','LineWidth',2,'Color',[0.0745 0.6235 1]); hold on
plot(t_NWTL,'--s','LineWidth',2,'Color',[0.93 0.69 0.13]);

xlabel('{$\mu_u$}','Interpreter','latex')

set(gca,...
    'XLim',[1 5],...
    'XTick',1:5,...
    'XTickLabel',{'-10','-5','0','5','10'},...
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
print(gcf,'DivertionRate_umean.pdf','-dpdf','-painters')


%% u_mean: 绘制总成本
figure('Units','inches','Position',[1 1 4.8 3.0])

plot(TC_WTL,'-o','LineWidth',2,'Color',[0.0745 0.6235 1]); hold on
plot(TC_NWTL,'--s','LineWidth',2,'Color',[0.93 0.69 0.13]);

xlabel('{$\mu_u$}','Interpreter','latex')

set(gca,...
    'XLim',[1 5],...
    'XTick',1:5,...
    'XTickLabel',{'-10','-5','0','5','10'},...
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

print(gcf,'TotalCost_umean.pdf','-dpdf','-painters')