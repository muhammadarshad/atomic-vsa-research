# ==============================================================================
# SAMPLE DATA GENERATOR
# Creates synthetic but realistic CSV files for demos
# ==============================================================================

function generate_patients_csv(filepath::String, n::Int=100)
    diagnoses = ["Hypertension", "Diabetes", "Pneumonia", "Healthy", "Arrhythmia", "COPD"]
    genders = ["Male", "Female"]
    
    open(filepath, "w") do f
        println(f, "PatientID,Age,Gender,SBP,DBP,HR,Temperature,Diagnosis")
        
        for i in 1:n
            id = "P$(lpad(i, 3, '0'))"
            age = rand(25:85)
            gender = rand(genders)
            
            # Generate correlated vitals based on diagnosis
            diag = rand(diagnoses)
            
            sbp = if diag == "Hypertension"
                rand(140:190)
            elseif diag == "Healthy"
                rand(110:130)
            else
                rand(100:160)
            end
            
            dbp = if diag == "Hypertension"
                rand(90:120)
            elseif diag == "Healthy"
                rand(65:82)
            else
                rand(60:100)
            end
            
            hr = if diag == "Arrhythmia"
                rand(90:150)
            elseif diag == "Healthy"
                rand(60:80)
            else
                rand(55:110)
            end
            
            temp = if diag == "Pneumonia"
                round(rand() * 2.5 + 38.0, digits=1)  # 38.0 - 40.5
            elseif diag == "Healthy"
                round(rand() * 0.8 + 36.4, digits=1)   # 36.4 - 37.2
            else
                round(rand() * 1.5 + 36.5, digits=1)   # 36.5 - 38.0
            end
            
            println(f, "$id,$age,$gender,$sbp,$dbp,$hr,$temp,$diag")
        end
    end
end

function generate_retail_csv(filepath::String, n::Int=100)
    categories = ["Dairy", "Produce", "Bakery", "Meat", "Frozen", "Beverages", "Snacks"]
    
    open(filepath, "w") do f
        println(f, "SKU,Category,Price,StockLevel,DailySales,WastePercent,ShelfLife")
        
        for i in 1:n
            sku = "SKU$(lpad(i, 3, '0'))"
            cat = rand(categories)
            
            price = if cat == "Meat"
                round(rand() * 15 + 5, digits=2)
            elseif cat == "Beverages"
                round(rand() * 4 + 1, digits=2)
            else
                round(rand() * 8 + 1, digits=2)
            end
            
            stock = if cat == "Produce"
                rand(20:200)  # High turnover
            elseif cat == "Frozen"
                rand(50:300)  # High stock
            else
                rand(30:150)
            end
            
            daily_sales = max(1, stock ÷ rand(3:10))
            
            waste = if cat in ["Produce", "Dairy", "Bakery"]
                round(rand() * 8 + 1, digits=1)  # 1-9% waste
            elseif cat == "Frozen"
                round(rand() * 1.5, digits=1)     # 0-1.5% waste
            else
                round(rand() * 3, digits=1)       # 0-3% waste
            end
            
            shelf_life = if cat == "Produce"
                rand(3:7)
            elseif cat == "Dairy"
                rand(7:21)
            elseif cat == "Frozen"
                rand(90:365)
            elseif cat == "Bakery"
                rand(2:5)
            else
                rand(30:180)
            end
            
            println(f, "$sku,$cat,$price,$stock,$daily_sales,$waste,$shelf_life")
        end
    end
end
