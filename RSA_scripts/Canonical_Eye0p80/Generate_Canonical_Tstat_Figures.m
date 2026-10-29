% Publication figures for one-sample t maps with canonical BY-FDR decisions.
clear; clc; close all;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
root=fullfile(repo,'RSA_Outputs','Canonical_Eye0p80_2026'); out=fullfile(root,'Figures');
models={'AlexNet','AlexNet','ResNet18','ResNet18','ResNet50','ResNet50'};
pre={'Places365','ImageNet','Places365','ImageNet','Places365','ImageNet'};
slugs={'alexnet_places365','alexnet_imagenet','resnet18_places365','resnet18_imagenet','resnet50_places365','resnet50_imagenet'};
conds={'Good-attended','Bad-attended','Good-distracted','Bad-distracted'}; times=-100:4:596;
for m=1:6
    s=load(fullfile(root,'Statistics',[slugs{m} '_canonical_inference.mat']),'result');
    tmap=s.result.tmap; sig=s.result.significant_BY; L=size(tmap,1); lim=max(abs(tmap),[],'all');
    f=figure('Visible','off','Color','w','Position',[40 40 1750 980]); tl=tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
    for c=1:4
        ax=nexttile(tl); imagesc(ax,times,1:L,squeeze(tmap(:,c,:))); set(ax,'YDir','reverse'); clim(ax,[-lim lim]); colormap(ax,redblue()); hold(ax,'on');
        xline(ax,0,'--k','LineWidth',1.1); overlay(ax,squeeze(sig(:,c,:)),times);
        title(ax,[conds{c} ' Condition'],'FontWeight','bold'); xlabel(ax,'Time (ms)'); ylabel(ax,'CNN Layer');
        yticks(ax,unique(round(linspace(1,L,min(L,6))))); set(ax,'FontSize',12,'LineWidth',1,'Box','on'); cb=colorbar(ax); ylabel(cb,'one-sample t');
    end
    title(tl,[models{m} '–' pre{m} ': one-sample t with BY-FDR'],'FontSize',16,'FontWeight','bold');
    base=fullfile(out,[slugs{m} '_one_sample_t_BY_FDR']);
    exportgraphics(f,[base '.pdf'],'ContentType','vector'); exportgraphics(f,[base '.png'],'Resolution',300); close(f);
end
function overlay(ax,mask,times)
for l=1:size(mask,1)
    d=diff([false,mask(l,:),false]); a=find(d==1); b=find(d==-1)-1;
    for k=1:numel(a)
        plot(ax,times([a(k),b(k)]),[l,l],'-k','LineWidth',2.2);
    end
end
end
function c=redblue(),n=256;x=linspace(0,1,n/2)';c=[x x ones(n/2,1);ones(n/2,1) flipud(x) flipud(x)];end
