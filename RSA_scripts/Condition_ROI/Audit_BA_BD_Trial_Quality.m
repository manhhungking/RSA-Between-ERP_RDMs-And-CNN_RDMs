%% Audit accepted/rejected/invalid ERP trials by condition, all participants.
clear; clc;
script_dir=fileparts(mfilename('fullpath'));
repo_dir=fileparts(fileparts(script_dir));
n300_dir=fileparts(fileparts(fileparts(repo_dir)));
erp_dir=fullfile(n300_dir,'ERP_real_world(8)');
out_dir=fullfile(repo_dir,'RSA_Outputs','Condition_ROI','Exploratory_BA_Diagnosis');
if ~isfolder(out_dir), mkdir(out_dir); end
bins={1:360,721:1080,361:720,1081:1440};
labels=["GA","BA","GD","BD"];
rows=struct([]);
for participant=6:39
    s=load(fullfile(erp_dir,sprintf('S%d.erp',participant)),'-mat');
    ERP=s.ERP;
    assert(ERP.nbin>=1440);
    fields={'accepted','rejected','invalid'};
    for f=1:numel(fields)
        assert(isfield(ERP.ntrials,fields{f}));
        assert(numel(ERP.ntrials.(fields{f}))>=1440);
    end
    for c=1:4
        b=bins{c};
        r.Participant=participant;
        r.Condition=labels(c);
        r.ValidERPStimuli=nnz(any(any(ERP.bindata(4:29,:,b)~=0,1),2));
        r.AcceptedTrials=sum(ERP.ntrials.accepted(b));
        r.RejectedTrials=sum(ERP.ntrials.rejected(b));
        r.InvalidTrials=sum(ERP.ntrials.invalid(b));
        r.RejectedFraction=r.RejectedTrials / max(1, ...
            r.AcceptedTrials+r.RejectedTrials+r.InvalidTrials);
        rows=[rows;r]; %#ok<AGROW>
    end
end
T=struct2table(rows);
writetable(T,fullfile(out_dir,'trial_quality_by_participant.csv'));
ba=T(T.Condition=="BA",:); bd=T(T.Condition=="BD",:);
assert(isequal(ba.Participant,bd.Participant));
fprintf('BA minus BD valid stimuli: mean %.3f\n',mean(ba.ValidERPStimuli-bd.ValidERPStimuli));
fprintf('BA minus BD accepted trials: mean %.3f\n',mean(ba.AcceptedTrials-bd.AcceptedTrials));
fprintf('BA minus BD rejection fraction: mean %.4f\n',mean(ba.RejectedFraction-bd.RejectedFraction));
