set.seed(77) # probably shouldn't matter for SVM but just in case
library('tictoc') # just to test timing
tic("loading dataset")

library('sqldf')
f <- file("D://Oulun//Summer Internship//N300 1//Individual_ERP_Realworld(10)//all_trials_global.csv")
df <- sqldf("select * from f", dbname = tempfile(), file.format = list(header = T, row.names = F, sep=",")) # much faster SQL csv loader
# df <- read.csv("C://Users//tempadmin//Documents//MATLAB//DATA//N300//all_trials.csv", sep=",") # traditional csv loader

toc()

## data cleaning, adding variables to measure main effects
# df <- subset(df, df$category == 'GA' | df$category == 'BA' | df$category == 'GD' | df$category == 'BD')
df$category <- as.factor(df$category_labels)
df$attention <- as.factor(ifelse(grepl('A',df$category), 'attended', 'distracted'))
df$exemplar <- as.factor(ifelse(startsWith(as.character(df$category),'G'), 'good', 'bad'))

drops <- c("M1","M2","M3","M30")
df <- df[ , !(names(df) %in% drops)]

ROIs <- c(paste("M4","M5","M7",sep="+"),paste("M4","M7","M8",sep="+"),paste("M4","M6","M8",sep="+"),
          paste("M5","M9","M13",sep="+"),paste("M5","M7","M9",sep="+"),paste("M6","M8","M10",sep="+"),
          paste("M6","M10","M14",sep="+"),paste("M9","M13","M17",sep="+"),paste("M7","M9","M11",sep="+"),
          paste("M8","M10","M12",sep="+"),paste("M10","M14","M18",sep="+"),paste("M9","M11","M17",sep="+"),
          paste("M10","M12","M18",sep="+"),paste("M11","M12","M19",sep="+"),paste("M13","M17","M21",sep="+"),
          paste("M11","M15","M17",sep="+"),paste("M11","M15","M19",sep="+"),paste("M12","M16","M19",sep="+"),
          paste("M12","M16","M18",sep="+"),paste("M14","M18","M22",sep="+"),paste("M15","M17","M21",sep="+"),
          paste("M15","M16","M19",sep="+"),paste("M16","M18","M22",sep="+"),paste("M15","M21","M23",sep="+"),
          paste("M15","M20","M23",sep="+"),paste("M15","M16","M20",sep="+"),paste("M16","M20","M24",sep="+"),
          paste("M16","M22","M24",sep="+"),paste("M21","M23","M25",sep="+"),paste("M23","M25","M27",sep="+"),
          paste("M20","M23","M27",sep="+"),paste("M20","M27","M28",sep="+"),paste("M20","M24","M28",sep="+"),
          paste("M22","M24","M26",sep="+"),paste("M24","M26","M28",sep="+"),paste("M25","M27","M29",sep="+"),
          paste("M27","M28","M29",sep="+"),paste("M26","M28","M29",sep="+"),
          paste("M7","M8","M12","M11",sep="+"))


trial <- 1
# Debug
sprintf("Number of row of all trials in ERP file: %d", nrow(df))

trial_vec <- rep(0,nrow(df))
for (i in 1:nrow(df)) {  
  if (i != nrow(df)){
    if (df$PID[i+1]!=df$PID[i]){
      trial_vec[i] <- trial
      trial <- 1
    }
    else if (df$timepoint[i+1]<df$timepoint[i]){
      trial_vec[i] <- trial
      trial <- trial+1
    }
    else {trial_vec[i] <- trial}
  }
  else {trial_vec[i] <- trial}
  if (i%%10000==0) {print(as.character(i))}
}

df$trial <- trial_vec

att_cl1 <- df[df$timepoint >= 184 & df$timepoint <= 232 & df$attention == "attended",]
att_cl1_m <- aggregate(.~ PID + category_labels + category + attention + exemplar + trial, att_cl1, mean)
att_cl1_m$timepoint <- "184-232ms"

att_cl2 <- df[df$timepoint >= 256 & df$timepoint <= 300 & df$attention == "attended",]
att_cl2_m <- aggregate(.~ PID + category_labels + category + attention + exemplar + trial, att_cl2, mean)
att_cl2_m$timepoint <- "256-300ms"

att_cl3 <- df[df$timepoint >= 344 & df$timepoint <= 528 & df$attention == "attended",]
att_cl3_m <- aggregate(.~ PID + category_labels + category + attention + exemplar + trial, att_cl3, mean)
att_cl3_m$timepoint <- "344-528ms"


dst_cl1 <- df[df$timepoint >= 60 & df$timepoint <= 84 & df$attention == "distracted",]
dst_cl1_m <- aggregate(.~ PID + category_labels + category + attention + exemplar + trial, dst_cl1, mean)
dst_cl1_m$timepoint <- "60-84ms"

dst_cl2 <- df[df$timepoint >= 188 & df$timepoint <= 220 & df$attention == "distracted",]
dst_cl2_m <- aggregate(.~ PID + category_labels + category + attention + exemplar + trial, dst_cl2, mean)
dst_cl2_m$timepoint <- "188-220ms"

dst_cl3 <- df[df$timepoint >= 284 & df$timepoint <= 312 & df$attention == "distracted",]
dst_cl3_m <- aggregate(.~ PID + category_labels + category + attention + exemplar + trial, dst_cl3, mean)
dst_cl3_m$timepoint <- "284-312ms"

dst_cl4 <- df[df$timepoint >= 364 & df$timepoint <= 416 & df$attention == "distracted",]
dst_cl4_m <- aggregate(.~ PID + category_labels + category + attention + exemplar + trial, dst_cl4, mean)
dst_cl4_m$timepoint <- "364-416ms"

dst_cl5 <- df[df$timepoint >= 424 & df$timepoint <= 464 & df$attention == "distracted",]
dst_cl5_m <- aggregate(.~ PID + category_labels + category + attention + exemplar + trial, dst_cl5, mean)
dst_cl5_m$timepoint <- "424-464ms"

dst_cl6 <- df[df$timepoint >= 500 & df$timepoint <= 536 & df$attention == "distracted",]
dst_cl6_m <- aggregate(.~ PID + category_labels + category + attention + exemplar + trial, dst_cl6, mean)
dst_cl6_m$timepoint <- "500-536ms"

df_cl <- rbind(att_cl1_m, att_cl2_m, att_cl3_m, 
               dst_cl1_m, dst_cl2_m, dst_cl3_m, dst_cl4_m, dst_cl5_m, dst_cl6_m)
df_cl$timepoint <- as.factor(df_cl$timepoint)
  
df_cl[startsWith(names(df_cl),"M")] <- scale(df_cl[startsWith(names(df_cl),"M")])

# For each ROI do SVM to find which channel contributes the most to the cluster significant.

## pre-writing formulas to be used in SVM
exp_fml <- list()

for (i in 1:length(ROIs)){
  fml_i <- as.formula(paste('exemplar ~ ', ROIs[i]))
  exp_fml[[i]] <- fml_i
}

library('foreach')
library('doParallel')

# df <- subset(df_pc, df_pc$attention=="distracted")

tic("performed parallel searchlight SVM")

n_cores <- detectCores()
cluster <- makeCluster(n_cores - 2) # needs to be changed to not use all of CSC cores on one job? XD
registerDoParallel(cluster)

result <-  
  foreach(fml = exp_fml, .combine = rbind, .inorder = F) %:%  # for each ROI (3 adjacent channels)
  foreach(tp = unique(df_cl$timepoint), .combine = rbind, .inorder = F) %:%      # for each timepoint
  foreach(sub = unique(df_cl$PID), .combine = rbind, .inorder = F) %dopar% {   # for each subject

    char_fml <- paste(deparse(fml), collapse = " ")

    train <- df_cl[df_cl$PID!=sub & df_cl$timepoint==tp,] # leave one out procedure: use every other subject as training data
    test <- df_cl[df_cl$PID==sub & df_cl$timepoint==tp,] # test on the subject who was left out
    
    # train the classifier
    classifier <- e1071::svm(formula = fml,
                             data = train, 
                             type = 'C-classification', 
                             kernel = 'linear',
                             probability = F)
    
    y_pred <- predict(classifier, newdata = test) #, decision.values = TRUE, probability = TRUE)   # make predictions on the left out data
    
    res <- data.frame(exemplar = test$exemplar, pred = y_pred) #, atprob = attributes(y_pred)$probabilities[, 2])   # convenient dataframe for temporarily storing attention results
    
    
    # roc <- pROC::roc(as.factor(res_att$attention), res_att$atprob) 
    CM <- t(caret::confusionMatrix(res$exemplar, res$pred)$overall) # compute attention accuracy
    # att_res <- data.frame(roc = roc$auc[1], Effect="attention", Timepoint=tp, TestSub=sub)
    # att_res <- cbind(CM, att_res)
    char_effect <- as.character(test$attention[1]) # wanted output attention effect
    char_tp <- as.character(test$timepoint[1]) # Timepoint
    cbind(CM, Effect=char_effect, Timepoint=char_tp, TestSub=sub, Searchlight=char_fml) # store results
    
  }

stopCluster(cluster)

toc()

result_df <- as.data.frame(result)

tic("saving dataset")

write.csv(result_df, "D://Oulun//Summer Internship//N300 1//Individual_ERP_Realworld(10)//PCA_SVM_GvB_searchlight.csv") # write results to csv

toc()

#### Plotting heatmap ####

result_df <- read.csv("D://Oulun//Summer Internship//N300 1//Individual_ERP_Realworld(10)//PCA_SVM_GvB_searchlight.csv")

result_df <- result_df[, 2:12]

result_df$Effect <- as.factor(result_df$Effect)
result_df$Timepoint <- as.factor(result_df$Timepoint)
result_df$TestSub <- as.factor(result_df$TestSub)
result_df$Searchlight <- as.factor(result_df$Searchlight)

library('dplyr')
accs_all <- result_df %>%
  mutate(across(where(function(x) !is.factor(x)), as.numeric))

library('ggpubr')
tr <- "424-464ms"
ggboxplot(subset(accs_all, accs_all$Timepoint==tr),
          x = "Searchlight", y = "Accuracy", color = "Searchlight", 
          title = tr) +
  geom_abline(intercept = 0.5, slope = 0)


## Hung part
# Filtering the dataset for the desired timepoint range
tr_all <- c("184-232ms", "256-300ms", "344-528ms", "60-84ms", "188-220ms", "284-312ms", "364-416ms", "424-464ms", "500-536ms")

library(ggplot2)
library(imager)
library(scales)
library(stringr)
library(cowplot)
library(gridGraphics)
library(grid)
library(png)

# Load EEG channel locations image
img_path_no_bg <- "D:\\Oulun\\Summer Internship\\N300 1\\Searchlight\\Channels_map_no_background.png"
img <- readPNG(img_path_no_bg)
# img_path <- "D:\\Oulun\\Summer Internship\\N300 1\\Searchlight\\ROI_SVM_searchlight_lattice.png"
# img <- load.image(img_path)

# EEG channel positions
# channel_positions_old <- list(
#   M4 = c(340, 182), M5 = c(194, 229), M6 = c(482, 229),
#   M7 = c(289, 273), M8 = c(388, 272), M9 = c(209, 331),
#   M10 = c(469, 331), M11 = c(290, 360), M12 = c(386, 360),
#   M13 = c(107, 350), M14 = c(571, 350), M15 = c(261, 451),
#   M16 = c(416, 451), M17 = c(177, 426), M18 = c(500, 426),
#   M19 = c(338, 426), M20 = c(338, 508), M21 = c(106, 501),
#   M22 = c(570, 501), M23 = c(208, 521), M24 = c(469, 521),
#   M25 = c(195, 623), M26 = c(481, 623), M27 = c(289, 579),
#   M28 = c(388, 579), M29 = c(338, 670)
# )

channel_positions <- list(
  M4 = c(328, 124), M5 = c(194, 168), M6 = c(465, 168),
  M7 = c(282, 209), M8 = c(376, 209), M9 = c(206, 265),
  M10 = c(452, 265), M11 = c(284, 293), M12 = c(375, 293),
  M13 = c(110, 284), M14 = c(549, 284), M15 = c(255, 380),
  M16 = c(403, 379), M17 = c(177, 355), M18 = c(481, 355),
  M19 = c(330, 355), M20 = c(330, 432), M21 = c(110, 426),
  M22 = c(548, 426), M23 = c(206, 444), M24 = c(453, 444),
  M25 = c(194, 541), M26 = c(465, 541), M27 = c(282, 500),
  M28 = c(376, 500), M29 = c(330, 585)
)

# Precompute mean accuracy per Searchlight and Timepoint
mean_accs_all <- accs_all %>%
  group_by(Timepoint, Searchlight) %>%
  summarise(mean_accuracy = mean(Accuracy, na.rm = TRUE), .groups = "drop")

# Get min and max accuracy across all timepoints
acc_min <- min(mean_accs_all$mean_accuracy, na.rm = TRUE)
acc_max <- max(mean_accs_all$mean_accuracy, na.rm = TRUE)

for (tr in tr_all) {
  print(tr)
  # tr = "184-232ms"
  filtered_data <- subset(accs_all, accs_all$Timepoint == tr)

  # Aggregate the accuracy values by Searchlight (ROI) and Timepoint
  heatmap_data <- filtered_data %>%
    group_by(Searchlight) %>%
    summarise(mean_accuracy = mean(Accuracy, na.rm = TRUE))
  
  # Create a matrix of accuracy values (for plotting)
  roi_names <- unique(heatmap_data$Searchlight)
  num_rois <- length(roi_names)
  accuracy_matrix <- matrix(heatmap_data$mean_accuracy, ncol = num_rois, byrow = TRUE)
  
  # Convert to a data frame for ggplot
  heatmap_df <- data.frame(
    Searchlight = rep(roi_names, each = 1),
    ROI = seq_len(num_rois),
    Accuracy = c(accuracy_matrix)
  )
   
  # Plot the heatmap
  heatmap_plot <- ggplot(data = heatmap_df, aes(x = Searchlight, y = ROI, fill = Accuracy)) +
    geom_tile() +
    # scale_fill_gradient(low = "white", high = "red") +
    scale_fill_gradientn(
      colours = c("white", "white", "red"),
      values = scales::rescale(c(acc_min, 0.5, acc_max), from = c(acc_min, acc_max)),
      limits = c(acc_min, acc_max),
      # breaks = seq(acc_min, acc_max, length.out = 5),
      name = "Accuracy",
      oob = scales::squish
    ) +
    theme_minimal() +
    theme(
      legend.key = element_rect(colour = "black"),           # Border around each color box
      legend.background = element_rect(fill = "lightblue",       # Legend background color
                                       colour = "black",     # Border around the whole legend
                                       linewidth = 0.5)      # Border thickness
    ) +
    labs(title = paste("Heatmap of Accuracy for Timepoint", tr),
         x = "Searchlight ROI", y = "Searchlight ROI")
  
  # Extract the legend only
  legend <- get_legend(heatmap_plot)
  
  # # Print the plot to display
  # print(heatmap_plot)

  # # Define color scale based on heatmap range
  # color_scale <- col_numeric(
  #   palette = c("white", "red"),
  #   domain = c(acc_min, acc_max)
  #   # domain = range(heatmap_df$Accuracy, na.rm = TRUE)
  # )
  
  # Define color scale with threshold at 0.5
  color_scale <- function(x) {
    # Clamp values below 0.5 to 0.5
    x_clamped <- ifelse(x < 0.5, 0.5, x)
    scales::col_numeric(palette = c("white", "red"), domain = c(0.5, acc_max))(x_clamped)
  }
  
  # Map accuracy values to colors
  heatmap_df$Color <- sapply(heatmap_df$Accuracy, color_scale)
  
  # Store colors for later use
  roi_colors <- setNames(heatmap_df$Color, heatmap_df$Searchlight)
  print(roi_colors)  # Display the extracted colors
  
  # Function to normalize format (e.g., "exemplar ~ M10 + M12 + M18" -> "M10+M12+M18")
  normalize_format <- function(value) {
    channels <- str_extract_all(value, "M\\d+")[[1]]  # Extract channel names
    paste(sort(channels), collapse = "+")            # Sort and concatenate
  }
  
  # Create a lookup table for colors based on normalized Searchlight format
  roi_colors_normalized <- setNames(heatmap_df$Color, sapply(heatmap_df$Searchlight, normalize_format))
  
  
  # Plot image background
  par(mar = c(0, 0, 2, 0)) # Set margin top = 2
  plot(1, type = "n", xlim = c(0, 673), ylim = c(633, 0), xlab = "", ylab = "", axes = FALSE, asp = 1)
  # plot(img, axes = FALSE)
  
  # Add title
  title(main = paste("Heatmap for Timepoint:", tr), line = 1, outer = FALSE)
  
  # Plot each ROI
  for (i in 1:length(ROIs)) {
    roi <- ROIs[i]
    normalized_roi <- normalize_format(roi)
    print(roi)
    nodes <- strsplit(roi, "\\+")[[1]]
    
    # Get coordinates
    coords <- sapply(nodes, function(node) channel_positions[[node]])
    coords <- t(coords)
    
    # Get the correct color
    fill_color <- roi_colors_normalized[[normalized_roi]]
    
    # Use default color if not found
    if (is.null(fill_color)) {
      fill_color <- "white"  # Default color if no match found
      print("Error")
    }
    
    # Draw filled polygons with the color extracted from heatmap
    polygon(coords[,1], coords[,2], col = adjustcolor(fill_color, alpha.f = 1), border = "black")
  }
  
  # Overlay the channels image on top
  rasterImage(img, xleft = 0, ybottom = 633, xright = 673, ytop = 0)
  
  # Add channel points and labels
  # for (channel in names(channel_positions)) {
  #   pos <- channel_positions[[channel]]
  #   channel_num <- gsub("M", "", channel)
  #   points(pos[1], pos[2], pch = 19, cex = 0.8, col = "black")
  #   text(pos[1] , pos[2]+2, labels = channel_num, cex = 0.8, col = "black", pos = 4)
  # }
  

  # Save figure
  recorded_plot <- recordPlot()
  # Combine the plot and legend
  combined_plot <- plot_grid(recorded_plot, legend, ncol = 2, rel_widths = c(1, 0.2))
  
  # Show result
  print(combined_plot)
  file_name <- paste0("D:\\Oulun\\Summer Internship\\N300 1\\Searchlight\\Heatmap_Output\\Heatmap_for_Timepoint_", tr, ".png")
  
  # Save combined_plot as PNG
  ggsave(file_name, combined_plot, width = 10, height = 7, dpi = 300)
}


