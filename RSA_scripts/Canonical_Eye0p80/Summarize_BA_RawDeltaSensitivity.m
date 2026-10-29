function Summarize_BA_RawDeltaSensitivity()
% Same predefined delta-ROI family applied to the no-z-score sensitivity arm.
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
out=fullfile(repo,'RSA_Outputs','BA_Explanatory_Audit_Canonical_Eye0p80');
c=load(fullfile(repo,'RSA_Outputs','Canonical_Eye0p80_2026','cache','canonical_eye0p80_all142_rsa.mat'),'modelIndices','time_points');
r=load(fullfile(out,'Sensitivity','raw_all142_RSA.mat'),'raw_RSA');
names={'AlexNet','ResNet18','ResNet50'};conds={'Good-attended','Bad-attended','Good-distracted','Bad-distracted'};rois=[80 200;250 350];
rng(42,'twister');flips=2*(rand(10000,34)>.5)-1;rows={};
for a=1:3
    D=r.raw_RSA(:,c.modelIndices{2*a-1},:,:)-r.raw_RSA(:,c.modelIndices{2*a},:,:);first=size(rows,1)+1;
    for w=1:2
        tm=c.time_points>=rois(w,1)&c.time_points<=rois(w,2);
        for condition=1:4
            v=squeeze(mean(D(:,:,condition,tm),[2 4]));mu=mean(v);sd=std(v);half=tinv(.975,33)*sd/sqrt(34);
            rows(end+1,:)={names{a},conds{condition},rois(w,1),rois(w,2),mu,mu-half,mu+half,mu/sd,perm(v,flips),NaN,false}; %#ok<AGROW>
        end
    end
    ii=first:size(rows,1);q=by(cell2mat(rows(ii,9)));for j=1:numel(ii),rows{ii(j),10}=q(j);rows{ii(j),11}=q(j)<.05;end
end
T=cell2table(rows,'VariableNames',{'Model','Condition','ROIStartMs','ROIEndMs','RawMeanDeltaRho','CI95Low','CI95High','CohenDz','PPermutation','Q_BY','Significant_BY'});
writetable(T,fullfile(out,'Tables','raw_sensitivity_delta_ROI.csv'));disp(T(T.Significant_BY,:));
end
function p=perm(v,f),mu=mean(v);p=(nnz(abs(f*v/numel(v))>=abs(mu))+1)/(size(f,1)+1);end
function q=by(p),p=p(:);m=numel(p);[s,o]=sort(p);a=s.*m.*sum(1./(1:m))./(1:m)';a=flipud(cummin(flipud(a)));q=zeros(m,1);q(o)=min(a,1);end
