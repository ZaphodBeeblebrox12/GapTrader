import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Try to import candlestick module
try:
    from mplfinance.original_flavor import candlestick_ohlc
    import matplotlib.dates as mdates
    mplfinance_available = True
except ImportError:
    mplfinance_available = False
    print("Note: For candlestick charts, install: pip install mplfinance")

plt.style.use('dark_background')
plt.rcParams['figure.figsize'] = [20, 12]
plt.rcParams['font.size'] = 12

# =================== CONFIGURATION ===================
TICKER = "^NSEI"  # NIFTY 50
LOOKBACK_YEARS = 1
MIN_GAP_PERCENT = 0.2
FILL_DAYS = 60  # Look 60 trading days ahead for gap fill

# =================== DATA FETCHING ===================
def fetch_data():
    """Fetch data and handle MultiIndex columns properly"""
    print(f"Fetching {TICKER} data...")
    end_date = datetime.now()
    start_date = end_date - timedelta(days=LOOKBACK_YEARS * 365)
    
    # Download data
    data = yf.download(TICKER, start=start_date, end=end_date, progress=False)
    
    if data.empty:
        print("❌ No data received")
        return None
    
    # Debug: Check the structure
    print(f"Data shape: {data.shape}")
    print(f"Data columns type: {type(data.columns)}")
    print(f"First few columns: {list(data.columns)[:6]}")
    
    # Handle MultiIndex columns
    if isinstance(data.columns, pd.MultiIndex):
        print("⚠️ Data has MultiIndex columns, flattening...")
        # Flatten the MultiIndex columns
        data.columns = ['_'.join(col).strip() if isinstance(col, tuple) else col 
                       for col in data.columns]
    
    # Reset index to get Date as a column
    data = data.reset_index()
    
    # Standardize column names
    column_map = {}
    for col in data.columns:
        if 'Date' in str(col):
            column_map[col] = 'Date'
        elif 'Open' in str(col):
            column_map[col] = 'Open'
        elif 'High' in str(col):
            column_map[col] = 'High'
        elif 'Low' in str(col):
            column_map[col] = 'Low'
        elif 'Close' in str(col):
            column_map[col] = 'Close'
        elif 'Volume' in str(col):
            column_map[col] = 'Volume'
    
    data = data.rename(columns=column_map)
    
    # Ensure we have the required columns
    required_cols = ['Date', 'Open', 'High', 'Low', 'Close']
    missing_cols = [col for col in required_cols if col not in data.columns]
    if missing_cols:
        print(f"❌ Missing columns: {missing_cols}")
        print(f"Available columns: {list(data.columns)}")
        return None
    
    # Convert date column
    data['Date'] = pd.to_datetime(data['Date'])
    
    # Convert numeric columns
    for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors='coerce')
    
    print(f"✓ Data fetched: {len(data)} trading days")
    print(f"✓ Period: {data['Date'].min().date()} to {data['Date'].max().date()}")
    print(f"✓ Columns: {list(data.columns)}")
    
    return data

# =================== SIMPLE GAP DETECTION ===================
def find_gaps(data):
    """Find gaps in the price data"""
    gaps = []
    
    for i in range(1, len(data)):
        prev_row = data.iloc[i-1]
        curr_row = data.iloc[i]
        
        prev_high = float(prev_row['High'])
        prev_low = float(prev_row['Low'])
        curr_low = float(curr_row['Low'])
        curr_high = float(curr_row['High'])
        curr_date = curr_row['Date']
        
        # Gap UP: Today's low > Yesterday's high
        if curr_low > prev_high:
            gap_size = ((curr_low - prev_high) / prev_high) * 100
            if gap_size >= MIN_GAP_PERCENT:
                gaps.append({
                    'date': curr_date,
                    'type': 'UP',
                    'top': curr_low,  # Gap starts at today's low
                    'bottom': prev_high,  # Gap ends at yesterday's high
                    'size': gap_size,
                    'prev_close': float(prev_row['Close']),
                    'open': float(curr_row['Open']),
                    'index': i
                })
        
        # Gap DOWN: Today's high < Yesterday's low
        elif curr_high < prev_low:
            gap_size = ((prev_low - curr_high) / prev_low) * 100
            if gap_size >= MIN_GAP_PERCENT:
                gaps.append({
                    'date': curr_date,
                    'type': 'DOWN',
                    'top': prev_low,  # Gap starts at yesterday's low
                    'bottom': curr_high,  # Gap ends at today's high
                    'size': gap_size,
                    'prev_close': float(prev_row['Close']),
                    'open': float(curr_row['Open']),
                    'index': i
                })
    
    if gaps:
        gaps_df = pd.DataFrame(gaps)
        print(f"\n✓ Found {len(gaps_df)} gaps ≥{MIN_GAP_PERCENT}%")
        return gaps_df
    else:
        print(f"\n✗ No gaps ≥{MIN_GAP_PERCENT}% found")
        return pd.DataFrame()

# =================== GAP ANALYSIS ===================
def analyze_gaps(gaps_df, data):
    """Analyze gap filling"""
    if gaps_df.empty:
        return pd.DataFrame()
    
    results = []
    
    for _, gap in gaps_df.iterrows():
        gap_date = gap['date']
        gap_type = gap['type']
        gap_top = gap['top']
        gap_bottom = gap['bottom']
        gap_idx = gap['index']
        
        filled = False
        fill_date = None
        days_to_fill = None
        max_fill = 0
        fill_price = None
        
        # Look ahead for fill
        for days_ahead in range(1, min(FILL_DAYS + 1, len(data) - gap_idx)):
            idx = gap_idx + days_ahead
            row = data.iloc[idx]
            
            if gap_type == 'UP':
                # UP gap is filled when price goes below gap bottom
                if row['Close'] <= gap_bottom:
                    filled = True
                    fill_date = row['Date']
                    days_to_fill = days_ahead
                    fill_price = row['Close']
                    break
                # Track partial fill
                if row['Low'] < gap_top:
                    fill_pct = ((gap_top - row['Low']) / (gap_top - gap_bottom)) * 100
                    max_fill = max(max_fill, fill_pct)
            else:  # DOWN gap
                # DOWN gap is filled when price goes above gap top
                if row['Close'] >= gap_top:
                    filled = True
                    fill_date = row['Date']
                    days_to_fill = days_ahead
                    fill_price = row['Close']
                    break
                # Track partial fill
                if row['High'] > gap_bottom:
                    fill_pct = ((row['High'] - gap_bottom) / (gap_top - gap_bottom)) * 100
                    max_fill = max(max_fill, fill_pct)
        
        # Count touches
        touches = 0
        for i in range(gap_idx + 1, min(gap_idx + FILL_DAYS + 1, len(data))):
            row = data.iloc[i]
            if (row['Low'] <= gap_top <= row['High']) or (row['Low'] <= gap_bottom <= row['High']):
                touches += 1
        
        # Determine status
        if filled:
            status = 'FILLED'
        elif max_fill > 80:
            status = 'NEARLY FILLED'
        else:
            status = 'ACTIVE'
        
        results.append({
            'gap_date': gap_date,
            'type': gap_type,
            'top': gap_top,
            'bottom': gap_bottom,
            'size': gap['size'],
            'zone': f"{int(gap_bottom)}-{int(gap_top)}",
            'status': status,
            'filled': filled,
            'fill_date': fill_date,
            'days_to_fill': days_to_fill,
            'max_fill': max_fill,
            'touches': touches,
            'prev_close': gap['prev_close'],
            'gap_open': gap['open']
        })
    
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('gap_date', ascending=False).reset_index(drop=True)
    return results_df

# =================== PRINT RESULTS ===================
def print_gap_list(analysis_df):
    """Print formatted gap list"""
    if analysis_df.empty:
        return
    
    print("\n" + "="*110)
    print("GAP LIST")
    print("="*110)
    print(f"{'No.':>4} {'Date':<12} {'Type':<6} {'Size':<6} {'Zone':<18} {'Status':<15} {'Days':<6} {'Fill %':<8} {'Touches':<8}")
    print("-"*110)
    
    for idx, row in analysis_df.iterrows():
        # Date
        date_str = row['gap_date'].strftime('%Y-%m-%d')
        
        # Type with arrow
        if row['type'] == 'UP':
            type_str = "↑ UP"
            type_color = "\033[92m"
        else:
            type_str = "↓ DOWN"
            type_color = "\033[91m"
        
        # Status with icon
        if row['status'] == 'FILLED':
            status_str = "✓ FILLED"
            status_color = "\033[92m"
        elif row['status'] == 'NEARLY FILLED':
            status_str = "~ NEARLY"
            status_color = "\033[93m"
        else:
            status_str = "● ACTIVE"
            status_color = "\033[94m"
        
        # Fill info
        if row['filled']:
            days_str = f"{int(row['days_to_fill'])}d"
            fill_pct = "100%"
        else:
            days_str = "---"
            fill_pct = f"{row['max_fill']:.0f}%"
        
        print(f"{idx+1:>4}. {date_str:<12} "
              f"{type_color}{type_str:<6}\033[0m "
              f"{row['size']:>5.1f}% "
              f"{row['zone']:<18} "
              f"{status_color}{status_str:<15}\033[0m "
              f"{days_str:<6} "
              f"{fill_pct:<8} "
              f"{row['touches']:<8}")

# =================== CREATE CANDLESTICK CHART ===================
def create_candlestick_chart(data, analysis_df):
    """Create candlestick chart with gaps"""
    # Create figure
    fig, axes = plt.subplots(2, 1, figsize=(20, 14), 
                           gridspec_kw={'height_ratios': [3, 1]})
    ax1, ax2 = axes
    
    # Prepare data for candlestick
    plot_data = data.copy()
    plot_data['Date_num'] = mdates.date2num(plot_data['Date'])
    
    # Create OHLC data
    ohlc_data = []
    for i in range(len(plot_data)):
        row = plot_data.iloc[i]
        ohlc_data.append([
            float(row['Date_num']),
            float(row['Open']),
            float(row['High']),
            float(row['Low']),
            float(row['Close'])
        ])
    
    # Plot candlestick
    if mplfinance_available:
        try:
            candlestick_ohlc(ax1, ohlc_data, width=0.6, 
                           colorup='#26a69a', colordown='#ef5350', alpha=0.8)
            print("✓ Using candlestick chart")
        except Exception as e:
            print(f"⚠️ Candlestick error: {e}, using line plot")
            ax1.plot(plot_data['Date'], plot_data['Close'], 'w-', linewidth=2)
    else:
        ax1.plot(plot_data['Date'], plot_data['Close'], 'w-', linewidth=2)
        print("⚠️ Using line plot (install mplfinance for candlesticks)")
    
    # Plot gaps
    if not analysis_df.empty:
        for _, gap in analysis_df.iterrows():
            gap_date = gap['gap_date']
            top = float(gap['top'])
            bottom = float(gap['bottom'])
            gap_type = gap['type']
            status = gap['status']
            
            # Set colors
            if gap_type == 'UP':
                if status == 'FILLED':
                    color = '#00ff00'
                    alpha = 0.15
                elif status == 'NEARLY FILLED':
                    color = '#90ee90'
                    alpha = 0.2
                else:
                    color = '#32cd32'
                    alpha = 0.25
            else:  # DOWN gap
                if status == 'FILLED':
                    color = '#ff0000'
                    alpha = 0.15
                elif status == 'NEARLY FILLED':
                    color = '#ff6b6b'
                    alpha = 0.2
                else:
                    color = '#dc143c'
                    alpha = 0.25
            
            # Convert dates
            gap_date_num = mdates.date2num(gap_date)
            
            # Determine end date
            if gap['filled'] and gap['fill_date']:
                end_date_num = mdates.date2num(gap['fill_date'])
            else:
                end_date_num = plot_data['Date_num'].iloc[-1]
            
            # Draw rectangle
            rect_width = max(1, end_date_num - gap_date_num)
            rect = patches.Rectangle(
                (gap_date_num, bottom),
                rect_width,
                top - bottom,
                linewidth=1.5,
                edgecolor=color,
                facecolor=color,
                alpha=alpha,
                linestyle='--'
            )
            ax1.add_patch(rect)
            
            # Add label
            label = f"{gap_type} {gap['size']:.1f}%\n{gap['zone']}"
            ax1.annotate(
                label,
                xy=(gap_date_num, (top + bottom) / 2),
                xytext=(5, 0),
                textcoords='offset points',
                color='white',
                fontsize=9,
                bbox=dict(boxstyle='round', facecolor='black', alpha=0.7)
            )
    
    # Format chart
    ax1.set_title(f'{TICKER} Gap Analysis ({len(data)} trading days)', 
                 fontsize=16, fontweight='bold', pad=20)
    ax1.set_ylabel('Price', fontsize=12)
    ax1.grid(True, alpha=0.2, linestyle='--')
    
    # Format x-axis
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    ax1.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
    
    # Volume subplot
    ax2.bar(plot_data['Date'], plot_data['Volume'], color='gray', alpha=0.7, width=0.8)
    ax2.set_ylabel('Volume', fontsize=12)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    ax2.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
    ax2.grid(True, alpha=0.2, linestyle='--')
    
    plt.tight_layout()
    return fig

# =================== PRINT STATISTICS ===================
def print_statistics(analysis_df):
    """Print gap statistics"""
    if analysis_df.empty:
        return
    
    print("\n" + "="*110)
    print("STATISTICS")
    print("="*110)
    
    total_gaps = len(analysis_df)
    up_gaps = len(analysis_df[analysis_df['type'] == 'UP'])
    down_gaps = len(analysis_df[analysis_df['type'] == 'DOWN'])
    filled_gaps = len(analysis_df[analysis_df['filled']])
    active_gaps = total_gaps - filled_gaps
    
    print(f"\n📊 GAP COUNTS:")
    print(f"   Total gaps: {total_gaps}")
    print(f"   • Gap Up: {up_gaps} ({up_gaps/total_gaps*100:.1f}%)")
    print(f"   • Gap Down: {down_gaps} ({down_gaps/total_gaps*100:.1f}%)")
    print(f"   • Filled: {filled_gaps} ({filled_gaps/total_gaps*100:.1f}%)")
    print(f"   • Active: {active_gaps} ({active_gaps/total_gaps*100:.1f}%)")
    
    print(f"\n📈 GAP SIZE:")
    print(f"   Average: {analysis_df['size'].mean():.2f}%")
    print(f"   Largest: {analysis_df['size'].max():.2f}%")
    print(f"   Smallest: {analysis_df['size'].min():.2f}%")
    
    if filled_gaps > 0:
        filled_df = analysis_df[analysis_df['filled']]
        avg_days = filled_df['days_to_fill'].mean()
        print(f"\n⏱️ FILL TIME:")
        print(f"   Average days to fill: {avg_days:.1f}")
        print(f"   Fastest fill: {filled_df['days_to_fill'].min():.0f} days")
        print(f"   Slowest fill: {filled_df['days_to_fill'].max():.0f} days")
    
    print(f"\n🎯 RECENT GAPS:")
    recent = analysis_df.head(5)
    for _, gap in recent.iterrows():
        date_str = gap['gap_date'].strftime('%m-%d')
        arrow = "↑" if gap['type'] == 'UP' else "↓"
        status_icon = "✓" if gap['filled'] else "●"
        print(f"   {date_str}: {arrow} {gap['size']:.1f}% at {gap['zone']} "
              f"({status_icon} {gap['status']}, {gap['touches']} touches)")

# =================== SAVE RESULTS ===================
def save_results(data, analysis_df):
    """Save data and analysis results"""
    if analysis_df.empty:
        return
    
    # Save price data
    data.to_csv('nifty_price_data.csv', index=False)
    
    # Save analysis
    save_df = analysis_df.copy()
    save_df['gap_date'] = save_df['gap_date'].dt.strftime('%Y-%m-%d')
    save_df['fill_date'] = save_df['fill_date'].apply(
        lambda x: x.strftime('%Y-%m-%d') if pd.notnull(x) else ''
    )
    
    save_df.to_csv('nifty_gap_analysis.csv', index=False)
    
    print("\n💾 SAVED FILES:")
    print("   • nifty_price_data.csv - Price history")
    print("   • nifty_gap_analysis.csv - Gap analysis")

# =================== MAIN FUNCTION ===================
def main():
    print("="*80)
    print("NIFTY GAP ANALYSIS TOOL")
    print("="*80)
    print(f"Ticker: {TICKER}")
    print(f"Lookback: {LOOKBACK_YEARS} year(s)")
    print(f"Min gap size: {MIN_GAP_PERCENT}%")
    print(f"Fill window: {FILL_DAYS} trading days")
    print("="*80)
    
    try:
        # Step 1: Fetch data
        print("\n1️⃣ FETCHING DATA...")
        data = fetch_data()
        if data is None:
            return
        
        # Step 2: Detect gaps
        print("\n2️⃣ DETECTING GAPS...")
        gaps_df = find_gaps(data)
        if gaps_df.empty:
            return
        
        # Step 3: Analyze gaps
        print("\n3️⃣ ANALYZING GAPS...")
        analysis_df = analyze_gaps(gaps_df, data)
        print(f"✓ Analyzed {len(analysis_df)} gaps")
        
        # Step 4: Print results
        print_gap_list(analysis_df)
        print_statistics(analysis_df)
        
        # Step 5: Create chart
        print("\n4️⃣ CREATING CHART...")
        fig = create_candlestick_chart(data, analysis_df)
        
        # Step 6: Save results
        print("\n5️⃣ SAVING RESULTS...")
        save_results(data, analysis_df)
        
        # Save and show chart
        plt.savefig('nifty_gap_analysis.png', dpi=150, bbox_inches='tight', 
                   facecolor='black', edgecolor='black')
        print("   • nifty_gap_analysis.png - Chart")
        
        plt.show()
        
        print("\n" + "="*80)
        print("✅ ANALYSIS COMPLETE!")
        print("="*80)
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()

# =================== RUN SCRIPT ===================
if __name__ == "__main__":
    main()